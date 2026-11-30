"""Shared types of the rolling-horizon funding program.

The program plans the fund's collateral and funding decisions over planning days
``h = 0 ... n - 1`` from the decision day ``t`` (``n = min(H, horizon - t + 1)``, with the
planning length ``H = PLANNING_DAYS`` and the sensitivities ``PLANNING_DAY_SENSITIVITIES``);
only the decisions of ``h = 0`` are executed. This module holds what every part of the
program shares:

* ``PlanningInputs``: everything the program reads, derived from the observation of the
  decision, the contract terms and the funding terms notified, under the forecasting rules
  common to every policy that looks ahead;
* ``LinearProgram`` and ``ProgramBuilder``: a linear program with named variables in a fixed
  declared order, named constraints, sparse coefficients and one objective per stage of the
  lexicographic solve;
* ``PlanSolution``: the values of a solve, the value achieved at each stage, the residual of
  every constraint and the status;
* ``DayZeroDecision``: the decisions of planning day 0 read from a solution, before rounding;
* the constants of the program and the naming and ordering convention of its variables and
  constraints, so that the formulation, the solver and the policy that reads the solution
  agree exactly.

Conventions. Amounts are USD millions; quantities are line units (face for a note, index
units for the equity line); prices are the dirty value of one unit at the previous close,
USD millions per unit; rates, haircuts, valuation percentages and costs are decimals. Every
amount is non-negative unless stated: obligations and inflows are magnitudes and their
direction is given by the field. Sequences indexed ``[i]`` follow ``securities``, ``[j]``
follow ``locations`` and ``[h]`` the planning days; ``h`` is relative to the decision day.

Variables and constraints. A name is ``family[key,...]``: a family from ``VariableFamily``
or ``ConstraintFamily`` and keys made of security lines, location tokens
(``location_token``), obligation classes and planning days. ``variable_names`` and
``constraint_names`` give the complete declared order; every program of the same inputs and
day-0 coverage modes has exactly those names in that order.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Final

import numpy as np
import numpy.typing as npt

from marginbound.config.schema import RoundingDirection
from marginbound.institution.inventory import (
    REPO_POOL,
    STANDBY_POOL,
    Location,
    LocationKind,
)
from marginbound.simulation.errors import OptimiserError
from marginbound.simulation.obligations import ObligationKind
from marginbound.simulation.plain import PlainValue

# Errors ---------------------------------------------------------------------------------


class PlanningError(OptimiserError):
    """Base class of the errors of the rolling-horizon program; a path that meets one has a
    computational status, never a financial one."""


class PlanningInputError(PlanningError):
    """Raised when planning inputs are malformed or inconsistent."""


class ProgramError(PlanningError):
    """Raised when a linear program is malformed or used with values of the wrong shape."""


class SolverError(PlanningError):
    """Raised when a solve does not produce an accepted solution."""


# Constants ------------------------------------------------------------------------------

PLANNING_DAYS: Final = 5
"""Planning days of the program, the decision day included, before truncation at the
horizon."""
PLANNING_DAY_SENSITIVITIES: Final = (3, 10)
"""Declared sensitivities of the planning length."""
MAX_PLANNING_DAYS: Final = 10
"""Longest plan accepted, the decision day included."""
CUSHION: Final = 1e-5
"""Cushion of the day-0 rows, USD millions (or line units for a sale limit): every positive
day-0 obligation and imposed coverage requirement is raised by it, and day-0 draw, sale and
capacity bounds are lowered by it."""
ROUNDING_GRID: Final = 1e-6
"""Grid on which executed day-0 actions are rounded towards feasibility: USD millions for
amounts and line units for Treasury quantities (one unit is worth about USD 1 million); the
equity line uses the finer grid of ``quantity_grid_steps``."""
GRID_STEPS: Final = 1_000_000
"""Grid points per USD million or per line unit: ``1 / ROUNDING_GRID``, exact."""
HOLD_ABSOLUTE: Final = 1e-6
"""Absolute part of the tolerance within which a later stage holds an earlier optimum."""
HOLD_RELATIVE: Final = 1e-7
"""Relative part of the tolerance within which a later stage holds an earlier optimum."""
CHECK_TOLERANCE: Final = 1e-6
"""Largest residual of any constraint or bound, and largest gap between a stage value
recomputed from the solution and the value the solver reports, in an accepted solution."""
UNMET_WEIGHT_STEP: Final = 0.05
"""Step of the unmet-amount weights: ``1 - UNMET_WEIGHT_STEP * rank``."""
MARGIN_QUANTILE: Final = 0.95
"""Quantile of the cumulative net margin flow used as the margin forecast."""
MARGIN_QUANTILE_SENSITIVITIES: Final = (0.50, 0.99)
"""Declared sensitivities of the margin-forecast quantile."""
SETTLEMENT_LAG: Final = 1
"""Business days from a sale or unwind decided on a planning day to its settlement in the
securities window; the only lag the program values."""
_ROUNDING_GUARD: Final = 1e-9
"""Fraction of a grid step within which a value is taken to be on a grid point."""
_ROUNDING_ULPS: Final = 8.0
"""Relative distance to a grid point, in units of the double-precision epsilon of the
number of steps, within which a value is taken to be on that point; covers the error of
computing the number of steps and of earlier arithmetic on a value that is on the grid."""
_MAX_GRID_STEPS: Final = 10**15
"""Finest quantity grid, grid points per line unit."""
_EXACT_STEPS: Final = 2.0**52
"""Number of steps from which every double is closer to a grid point than the grid's
resolution: values that large are returned unchanged."""
_GOLDEN: Final = (math.sqrt(5.0) - 1.0) / 2.0

WINDOW_CLASSES: Final = (
    ObligationKind.OVERNIGHT_REPO,
    ObligationKind.INCREMENTAL_BORROWING,
    ObligationKind.TERM_REPO,
    ObligationKind.STANDBY_INTEREST,
    ObligationKind.STANDBY_PRINCIPAL,
)
"""Cash obligation classes paid in the securities window (at 6c), in settlement order."""
DEADLINE_CLASSES: Final = (
    ObligationKind.VARIATION_MARGIN,
    ObligationKind.CLOSE_OUT,
    ObligationKind.COLLATERAL_INTEREST,
    ObligationKind.COMMITMENT_FEE,
)
"""Cash obligation classes paid at the cash deadline after the coverage deficits, in
settlement order."""
UNMET_CLASSES: Final = (*WINDOW_CLASSES, *DEADLINE_CLASSES)
"""Classes with an ``unmet`` variable on every planning day, in settlement order."""
GENERATED_CLASSES: Final = (
    ObligationKind.INCREMENTAL_BORROWING,
    ObligationKind.STANDBY_INTEREST,
)
"""Classes whose amounts on planning days ``h >= 1`` are generated by the formulation from
the balance variables; planning inputs carry none of them for ``h >= 1``."""
COVERAGE_CLASSES: Final[Mapping[LocationKind, ObligationKind]] = MappingProxyType(
    {
        LocationKind.REPO_POOL: ObligationKind.REPO_DEFICIT_CASH,
        LocationKind.STANDBY_POOL: ObligationKind.STANDBY_DEFICIT_CASH,
        LocationKind.CUSTODIAN: ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH,
    }
)
"""Obligation class of a coverage deficit at a location, by location kind."""


def hold_tolerance(value: float) -> float:
    """Tolerance within which a later stage holds an earlier optimum ``value``:
    ``max(HOLD_ABSOLUTE, HOLD_RELATIVE * |value|)``."""
    return max(HOLD_ABSOLUTE, HOLD_RELATIVE * abs(value))


def unmet_weight(kind: ObligationKind) -> float:
    """Weight of an unmet amount of a class in the unmet stages: ``1 - 0.05 k`` for the
    class of rank ``k`` (1 for the first class) in the settlement order."""
    return 1.0 - UNMET_WEIGHT_STEP * kind.rank


def coverage_class(location: Location) -> ObligationKind:
    """Obligation class of a coverage deficit at a location.

    Raises:
        PlanningInputError: If the location holds no collateral against a requirement.
    """
    try:
        return COVERAGE_CLASSES[location.kind]
    except KeyError:
        raise PlanningInputError(f"{location.label()} carries no coverage test") from None


def tie_break_weights(names: Sequence[str]) -> Mapping[str, float]:
    """Weights of the tie-break stage, strictly increasing in the order of ``names``.

    The weight of the ``k``-th of ``K`` names is ``1 + (k + frac((k + 1) g)) / K`` with
    ``g = (sqrt 5 - 1) / 2``: every weight lies in ``[1, 2)``, each is larger than the one
    before it, and the spacing is irregular, so that no two combinations of variables with
    equal sums of indices tie.

    Raises:
        ProgramError: If a name repeats.
    """
    if len(set(names)) != len(names):
        raise ProgramError("tie-break names must be distinct")
    count = len(names)
    weights: dict[str, float] = {}
    for k, name in enumerate(names):
        fraction = ((k + 1) * _GOLDEN) % 1.0
        weights[name] = 1.0 + (k + fraction) / count
    return MappingProxyType(weights)


def round_to_grid(
    value: float, direction: RoundingDirection, steps_per_unit: int = GRID_STEPS
) -> float:
    """``value`` on a grid of ``1 / steps_per_unit`` (``ROUNDING_GRID`` by default): the grid
    point at or below it (``DOWN``) or at or above it (``UP``), returned as the double
    nearest to that point. A value within ``max(1e-9 steps, 8 eps |steps|)`` of a grid point,
    with ``steps = value * steps_per_unit``, is that point in either direction, so that a
    value on the grid, or within a few ulps of it, is never moved a whole step and rounding
    is idempotent.

    Raises:
        ProgramError: If the value is not finite or the grid is not a positive integer
            number of steps per unit.
    """
    if not math.isfinite(value):
        raise ProgramError(f"cannot round {value!r}")
    if isinstance(steps_per_unit, bool) or not isinstance(steps_per_unit, int):
        raise ProgramError(f"invalid grid of {steps_per_unit!r} steps per unit")
    if steps_per_unit <= 0:
        raise ProgramError(f"invalid grid of {steps_per_unit!r} steps per unit")
    steps = value * steps_per_unit
    if abs(steps) >= _EXACT_STEPS:
        return value
    nearest = round(steps)
    tolerance = max(_ROUNDING_GUARD, _ROUNDING_ULPS * sys.float_info.epsilon * abs(steps))
    if abs(steps - nearest) <= tolerance:
        count = nearest
    elif direction is RoundingDirection.UP:
        count = math.ceil(steps)
    else:
        count = math.floor(steps)
    return count / steps_per_unit


def quantity_grid_steps(price: float) -> int:
    """Grid points per line unit on which executed quantities of a line worth ``price`` per
    unit are rounded: ``GRID_STEPS``, refined by a factor of ten for each power of ten in
    the price above 1 (``GRID_STEPS * 10^floor(log10 price)``), so that one step is worth
    less than ten times ``ROUNDING_GRID`` USD millions and, for a unit worth a power of
    ten, exactly ``ROUNDING_GRID``. Treasury notes priced near par keep the grid of
    ``ROUNDING_GRID`` units; the equity index unit, worth about USD 100 million, is
    rounded on a grid of ``1e-8`` units, worth ``1e-6``, not ``1e-4``.

    Raises:
        ProgramError: If the price is not finite and positive.
    """
    if not (math.isfinite(price) and price > 0.0):
        raise ProgramError(f"cannot set a quantity grid for a price of {price!r}")
    steps = GRID_STEPS
    scaled = price
    while scaled >= 10.0 and steps < _MAX_GRID_STEPS:
        scaled /= 10.0
        steps *= 10
    return steps


# Naming ---------------------------------------------------------------------------------


class VariableFamily(StrEnum):
    """Families of variables of the program; every variable is non-negative."""

    PLEDGE = "pledge"
    """``pledge[line,location,h]``: quantity moved from free inventory to the location on
    day ``h``, line units."""
    HELD = "held"
    """``held[line,location,h]``: unflagged quantity at the location counted as collateral
    after the day-``h`` decisions, line units."""
    FREE = "free"
    """``free[line,h]``: free quantity after the day-``h`` decisions, line units."""
    SELL = "sell"
    """``sell[line,h]``: free quantity sold on day ``h``, line units; executed at the
    close and settled at the securities window of ``h + 1``."""
    UNWIND = "unwind"
    """``unwind[line,h]``: repo-pool quantity of a Treasury sold on day ``h``, line units;
    settled at ``h + 1`` against the amounts due to the lender."""
    SUBSTITUTE_IN = "substitute_in"
    """``substitute_in[line,h]``: free Treasury delivered to the repo pool by substitution
    on day ``h``, line units."""
    SUBSTITUTE_OUT = "substitute_out"
    """``substitute_out[line,h]``: Treasury released from the repo pool by substitution on
    day ``h``, line units; free from day ``h + release_lag``."""
    CASH_DELIVERED = "cash_delivered"
    """``cash_delivered[location,h]``: cash delivered against a coverage deficit at the
    location, paid at the cash deadline of day ``h`` at the position of coverage
    deficits, USD millions."""
    BORROW = "borrow"
    """``borrow[h]``: new uncommitted incremental borrowing on day ``h``, USD millions."""
    DRAW = "draw"
    """``draw[h]``: new standby draw on day ``h``, USD millions."""
    INCREMENTAL_BALANCE = "incremental_balance"
    """``incremental_balance[h]``: incremental principal outstanding after day ``h``, the
    existing balance included, USD millions."""
    STANDBY_BALANCE = "standby_balance"
    """``standby_balance[h]``: standby principal drawn after day ``h``, the existing draw
    included, USD millions."""
    EQUITY_COUNTED = "equity_counted"
    """``equity_counted[h]``: equity value after haircut counted in the standby pool on day
    ``h``, USD millions."""
    CASH_WINDOW = "cash_window"
    """``cash_window[h]``: free cash after the securities window of day ``h``, USD
    millions."""
    CASH_DEADLINE = "cash_deadline"
    """``cash_deadline[h]``: free cash after the cash deadline of day ``h``, receipts
    included, USD millions."""
    UNMET = "unmet"
    """``unmet[class,h]``: unmet amount of a cash obligation class on day ``h``, USD
    millions."""
    UNMET_COVER = "unmet_cover"
    """``unmet_cover[location,h]``: unmet part of a coverage requirement at the location on
    day ``h``, USD millions."""
    BUFFER_UNITS = "buffer_units"
    """``buffer_units[line]``: free quantity counted in the terminal liquidity buffer,
    line units."""


class ConstraintFamily(StrEnum):
    """Families of constraints of the program."""

    LOCATION = "location"
    """``location[line,location,h]`` (=): quantity at the location carried from the day
    before, plus pledges, plus substitutions in, less substitutions out and unwinds."""
    INVENTORY = "inventory"
    """``inventory[line,h]`` (=): free quantity carried from the day before, less pledges,
    substitutions in and sales, plus releases becoming free."""
    UNWIND_SOURCE = "unwind_source"
    """``unwind_source[line,h]`` (<=), repo pool: quantity of a Treasury unwound or
    substituted out of the pool on day ``h`` at most the quantity held there before the
    day's deliveries (at the decision on day 0): collateral delivered to the pool on a day
    is not unflagged there until the next, so it cannot be unwound or released that day."""
    SUBSTITUTION = "substitution"
    """``substitution[h]`` (<=): collateral value released by substitution at most the
    collateral value delivered by it."""
    EQUITY_VALUE = "equity_value"
    """``equity_value[h]`` (<=): equity counted at most the equity held in the standby pool
    after haircut."""
    EQUITY_SHARE = "equity_share"
    """``equity_share[h]`` (<=): equity counted at most its share of the standby draw."""
    INCREMENTAL_ROLL = "incremental_roll"
    """``incremental_roll[h]`` (=): incremental balance rolled at the availability fraction
    plus new borrowing."""
    STANDBY_ROLL = "standby_roll"
    """``standby_roll[h]`` (=): standby balance carried plus new draws less principal
    repaid."""
    BORROW_CAPACITY = "borrow_capacity"
    """``borrow_capacity[h]`` (<=), ``h >= 1``: new borrowing within the availability
    fraction of the headroom under the lender cap."""
    STANDBY_LIMIT = "standby_limit"
    """``standby_limit[h]`` (<=), ``h >= 1``: draws of the plan within the amount
    available."""
    UNWIND_APPLICATION = "unwind_application"
    """``unwind_application[h]`` (<=), ``h >= 1``: proceeds of unwinds settling on day
    ``h`` at most the amounts due to the lender at 6c of day ``h`` in their scope."""
    COVERAGE = "coverage"
    """``coverage[location,h]`` (>=): collateral counted covers the amount secured."""
    NEW_FUNDING = "new_funding"
    """``new_funding[location,h]`` (<=), ``h >= 1``, at a draw location with a deficit with
    no new action on day ``h``: the day's new borrowing (repo pool) or draw (standby pool),
    plus at the repo pool the value of the units unwound the day before, at most the
    collateral value delivered there that day; collateral delivered on an earlier day of
    the plan cannot be counted again, so the unmet coverage of the day never finances new
    money."""
    NEW_FUNDING_SHARE = "new_funding_share"
    """``new_funding_share[standby_pool,h]`` (<=), where ``new_funding[standby_pool,h]`` is
    imposed and equity is eligible there: the part of the day's draw that equity may not
    cover (one minus its largest share) at most the Treasuries and cash delivered there
    that day."""
    UNWIND_ACCEPTANCE = "unwind_acceptance"
    """``unwind_acceptance[part,0]`` (>=): the acceptance test of today's unwinds, imposed
    when it holds with no action: at the haircut of the settlement day the repo pool,
    the unwound securities removed, with its cash collateral and the unmet part of a
    deficit called today, covers the amount secured with the interest accruing to the
    settlement day, less the part of the net proceeds that reduces it (``part``
    ``proceeds``: all of it; ``credit``: at most ``unwind_credit``)."""
    WINDOW_CASH = "window_cash"
    """``window_cash[h]`` (=): free cash after the securities window."""
    DEADLINE_PAYMENTS = "deadline_payments"
    """``deadline_payments[h]`` (>=): free cash covers the cash-deadline payments before
    the receipts of the deadline, less the same-cutoff netting credit."""
    DEADLINE_OWN_CASH = "deadline_own_cash"
    """``deadline_own_cash[h]`` (>=), on a day with a netting credit: free cash alone covers
    the cash-deadline payments to others than dealers (the cash part of coverage deficits
    and the commitment fee), so that receipts from dealers fund only the dealer payments
    actually made."""
    DEADLINE_CASH = "deadline_cash"
    """``deadline_cash[h]`` (=): free cash after the cash deadline, receipts included."""
    UNMET_CAP = "unmet_cap"
    """``unmet_cap[class,h]`` (<=), ``h >= 1``: unmet amount at most the amount due, for a
    class whose amount depends on decisions."""
    BUFFER_END = "buffer_end"
    """``buffer_end[line]`` (<=): buffer quantity at most the free quantity at the end."""
    BUFFER_SELLABLE = "buffer_sellable"
    """``buffer_sellable[line]`` (<=), ``n >= 2``: buffer quantity at most the free quantity
    on the last day a sale settles within the plan."""
    BUFFER_SALE_LIMIT = "buffer_sale_limit"
    """``buffer_sale_limit[line]`` (<=), equity with a daily sale limit and ``n >= 2``:
    buffer quantity within the sales the limit still permits by that day."""
    HOLD = "hold"
    """``hold[stage]``: an earlier stage held within its tolerance."""
    HOLD_UNMET = "hold_unmet"
    """``hold_unmet[class,0]``: a day-0 unmet amount held within its tolerance."""
    HOLD_UNMET_COVER = "hold_unmet_cover"
    """``hold_unmet_cover[location,0]``: a day-0 unmet coverage amount held."""


_KEY: Final = re.compile(r"^[A-Za-z0-9_.:\-]+$")
_NAME: Final = re.compile(r"^([a-z_0-9]+)\[([^\[\]]*)\]$")


def _key(value: str) -> str:
    if not (isinstance(value, str) and _KEY.match(value)):
        raise ProgramError(f"invalid name key {value!r}")
    return value


@functools.lru_cache(maxsize=None, typed=True)
def _name(family: StrEnum, *keys: str | int) -> str:
    parts = [str(k) if isinstance(k, int) else _key(k) for k in keys]
    return f"{family.value}[{','.join(parts)}]"


@functools.cache
def location_token(location: Location) -> str:
    """Key of a location in names: ``repo_pool``, ``standby_pool`` or
    ``custodian.<dealer>``.

    Raises:
        ProgramError: If the location holds no collateral or the dealer is not a valid key.
    """
    if location.kind is LocationKind.CUSTODIAN and location.dealer is not None:
        return f"custodian.{_key(location.dealer)}"
    if location.kind in (LocationKind.REPO_POOL, LocationKind.STANDBY_POOL):
        return location.kind.value
    raise ProgramError(f"{location.label()} is not a collateral location of the program")


def parse_name(name: str) -> tuple[str, tuple[str, ...]]:
    """``(family, keys)`` of a variable or constraint name.

    Raises:
        ProgramError: If the name does not follow the convention.
    """
    match = _NAME.match(name)
    if match is None:
        raise ProgramError(f"{name!r} does not follow family[key,...]")
    keys = tuple(match.group(2).split(",")) if match.group(2) else ()
    return match.group(1), keys


def pledge_name(line: str, location: Location, h: int) -> str:
    """Name of ``pledge[line,location,h]``."""
    return _name(VariableFamily.PLEDGE, line, location_token(location), h)


def held_name(line: str, location: Location, h: int) -> str:
    """Name of ``held[line,location,h]``."""
    return _name(VariableFamily.HELD, line, location_token(location), h)


def free_name(line: str, h: int) -> str:
    """Name of ``free[line,h]``."""
    return _name(VariableFamily.FREE, line, h)


def sell_name(line: str, h: int) -> str:
    """Name of ``sell[line,h]``."""
    return _name(VariableFamily.SELL, line, h)


def unwind_name(line: str, h: int) -> str:
    """Name of ``unwind[line,h]``."""
    return _name(VariableFamily.UNWIND, line, h)


def substitute_in_name(line: str, h: int) -> str:
    """Name of ``substitute_in[line,h]``."""
    return _name(VariableFamily.SUBSTITUTE_IN, line, h)


def substitute_out_name(line: str, h: int) -> str:
    """Name of ``substitute_out[line,h]``."""
    return _name(VariableFamily.SUBSTITUTE_OUT, line, h)


def cash_delivered_name(location: Location, h: int) -> str:
    """Name of ``cash_delivered[location,h]``."""
    return _name(VariableFamily.CASH_DELIVERED, location_token(location), h)


def borrow_name(h: int) -> str:
    """Name of ``borrow[h]``."""
    return _name(VariableFamily.BORROW, h)


def draw_name(h: int) -> str:
    """Name of ``draw[h]``."""
    return _name(VariableFamily.DRAW, h)


def incremental_balance_name(h: int) -> str:
    """Name of ``incremental_balance[h]``."""
    return _name(VariableFamily.INCREMENTAL_BALANCE, h)


def standby_balance_name(h: int) -> str:
    """Name of ``standby_balance[h]``."""
    return _name(VariableFamily.STANDBY_BALANCE, h)


def equity_counted_name(h: int) -> str:
    """Name of ``equity_counted[h]``."""
    return _name(VariableFamily.EQUITY_COUNTED, h)


def cash_window_name(h: int) -> str:
    """Name of ``cash_window[h]``."""
    return _name(VariableFamily.CASH_WINDOW, h)


def cash_deadline_name(h: int) -> str:
    """Name of ``cash_deadline[h]``."""
    return _name(VariableFamily.CASH_DEADLINE, h)


def unmet_name(kind: ObligationKind, h: int) -> str:
    """Name of ``unmet[class,h]``.

    Raises:
        ProgramError: If the class has no unmet variable.
    """
    if kind not in UNMET_CLASSES:
        raise ProgramError(f"{kind} has no unmet variable")
    return _name(VariableFamily.UNMET, kind.value, h)


def unmet_cover_name(location: Location, h: int) -> str:
    """Name of ``unmet_cover[location,h]``."""
    return _name(VariableFamily.UNMET_COVER, location_token(location), h)


def buffer_units_name(line: str) -> str:
    """Name of ``buffer_units[line]``."""
    return _name(VariableFamily.BUFFER_UNITS, line)


def location_row(line: str, location: Location, h: int) -> str:
    """Name of ``location[line,location,h]``."""
    return _name(ConstraintFamily.LOCATION, line, location_token(location), h)


def inventory_row(line: str, h: int) -> str:
    """Name of ``inventory[line,h]``."""
    return _name(ConstraintFamily.INVENTORY, line, h)


def unwind_source_row(line: str, h: int) -> str:
    """Name of ``unwind_source[line,h]``."""
    return _name(ConstraintFamily.UNWIND_SOURCE, line, h)


def substitution_row(h: int) -> str:
    """Name of ``substitution[h]``."""
    return _name(ConstraintFamily.SUBSTITUTION, h)


def equity_value_row(h: int) -> str:
    """Name of ``equity_value[h]``."""
    return _name(ConstraintFamily.EQUITY_VALUE, h)


def equity_share_row(h: int) -> str:
    """Name of ``equity_share[h]``."""
    return _name(ConstraintFamily.EQUITY_SHARE, h)


def incremental_roll_row(h: int) -> str:
    """Name of ``incremental_roll[h]``."""
    return _name(ConstraintFamily.INCREMENTAL_ROLL, h)


def standby_roll_row(h: int) -> str:
    """Name of ``standby_roll[h]``."""
    return _name(ConstraintFamily.STANDBY_ROLL, h)


def borrow_capacity_row(h: int) -> str:
    """Name of ``borrow_capacity[h]``, ``h >= 1``."""
    return _name(ConstraintFamily.BORROW_CAPACITY, h)


def standby_limit_row(h: int) -> str:
    """Name of ``standby_limit[h]``, ``h >= 1``."""
    return _name(ConstraintFamily.STANDBY_LIMIT, h)


def unwind_application_row(h: int) -> str:
    """Name of ``unwind_application[h]``, ``h >= 1``."""
    return _name(ConstraintFamily.UNWIND_APPLICATION, h)


UNWIND_ACCEPTANCE_PARTS: Final = ("proceeds", "credit")
"""Rows of the unwind acceptance test: the proceeds bound and the credit bound."""


def unwind_acceptance_row(part: str) -> str:
    """``unwind_acceptance[part,0]``.

    Raises:
        ProgramError: If the part is not one of ``UNWIND_ACCEPTANCE_PARTS``.
    """
    if part not in UNWIND_ACCEPTANCE_PARTS:
        raise ProgramError(f"no unwind acceptance row {part!r}")
    return _name(ConstraintFamily.UNWIND_ACCEPTANCE, part, 0)


def coverage_row(location: Location, h: int) -> str:
    """Name of ``coverage[location,h]``."""
    return _name(ConstraintFamily.COVERAGE, location_token(location), h)


def new_funding_row(location: Location, h: int) -> str:
    """Name of ``new_funding[location,h]``."""
    return _name(ConstraintFamily.NEW_FUNDING, location_token(location), h)


def new_funding_share_row(location: Location, h: int) -> str:
    """Name of ``new_funding_share[location,h]``."""
    return _name(ConstraintFamily.NEW_FUNDING_SHARE, location_token(location), h)


def window_cash_row(h: int) -> str:
    """Name of ``window_cash[h]``."""
    return _name(ConstraintFamily.WINDOW_CASH, h)


def deadline_payments_row(h: int) -> str:
    """Name of ``deadline_payments[h]``."""
    return _name(ConstraintFamily.DEADLINE_PAYMENTS, h)


def deadline_own_cash_row(h: int) -> str:
    """Name of ``deadline_own_cash[h]``."""
    return _name(ConstraintFamily.DEADLINE_OWN_CASH, h)


def deadline_cash_row(h: int) -> str:
    """Name of ``deadline_cash[h]``."""
    return _name(ConstraintFamily.DEADLINE_CASH, h)


UNMET_CAP_CLASSES: Final = (*GENERATED_CLASSES, ObligationKind.COMMITMENT_FEE)
"""Classes with an ``unmet_cap`` row on every planning day ``h >= 1``, in settlement order:
their amounts depend on the balance variables or on the standby draws of the plan."""


def unmet_cap_row(kind: ObligationKind, h: int) -> str:
    """Name of ``unmet_cap[class,h]``, ``h >= 1``.

    Raises:
        ProgramError: If the class has no such row.
    """
    if kind not in UNMET_CAP_CLASSES:
        raise ProgramError(f"{kind} has no unmet_cap row")
    return _name(ConstraintFamily.UNMET_CAP, kind.value, h)


def buffer_end_row(line: str) -> str:
    """Name of ``buffer_end[line]``."""
    return _name(ConstraintFamily.BUFFER_END, line)


def buffer_sellable_row(line: str) -> str:
    """Name of ``buffer_sellable[line]``."""
    return _name(ConstraintFamily.BUFFER_SELLABLE, line)


def buffer_sale_limit_row(line: str) -> str:
    """Name of ``buffer_sale_limit[line]``."""
    return _name(ConstraintFamily.BUFFER_SALE_LIMIT, line)


def hold_row(stage: str) -> str:
    """Name of ``hold[stage]``."""
    return _name(ConstraintFamily.HOLD, stage)


def hold_unmet_row(kind: ObligationKind) -> str:
    """Name of ``hold_unmet[class,0]``, which holds ``unmet[class,0]``."""
    if kind not in UNMET_CLASSES:
        raise ProgramError(f"{kind} has no unmet variable")
    return _name(ConstraintFamily.HOLD_UNMET, kind.value, 0)


def hold_unmet_cover_row(location: Location) -> str:
    """Name of ``hold_unmet_cover[location,0]``, which holds ``unmet_cover[location,0]``."""
    return _name(ConstraintFamily.HOLD_UNMET_COVER, location_token(location), 0)


# Stages ---------------------------------------------------------------------------------

LIQUIDITY_BUFFER_STAGE: Final = "liquidity_buffer"
"""Stage maximising the terminal liquidity buffer."""
COST_STAGE: Final = "cost"
"""Stage minimising funding, fee and liquidation cost."""
TIE_BREAK_STAGE: Final = "tie_break"
"""Stage minimising the weighted sum of the day-0 action variables."""


def unmet_stage(h: int) -> str:
    """Name of the stage minimising the weighted unmet amounts of day ``h``."""
    if isinstance(h, bool) or not isinstance(h, int) or h < 0:
        raise ProgramError(f"invalid planning day {h!r}")
    return f"unmet_{h}"


def stage_names(n: int) -> tuple[str, ...]:
    """Every stage in solve order for a plan of ``n`` days: ``unmet_0 ... unmet_{n-1}``,
    the liquidity buffer, the cost, the tie-break."""
    return (
        *(unmet_stage(h) for h in range(n)),
        LIQUIDITY_BUFFER_STAGE,
        COST_STAGE,
        TIE_BREAK_STAGE,
    )


# Planning inputs ------------------------------------------------------------------------


class InflowPosition(StrEnum):
    """Position of the day at which a known inflow arrives."""

    SECURITIES_WINDOW = "securities_window"
    """At 6a, before the payments of the securities window."""
    CASH_DEADLINE = "cash_deadline"
    """After the payments of the cash deadline; usable from the next day."""


@dataclass(frozen=True, slots=True)
class KnownObligation:
    """A cash obligation known at the decision, notified or forecast.

    Attributes:
        kind: Obligation class; a class of ``UNMET_CLASSES``.
        day: Planning day ``h`` on which it is due.
        amount: Amount due, USD millions, non-negative.
        counterparty: Counterparty paid.
    """

    kind: ObligationKind
    day: int
    amount: float
    counterparty: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ObligationKind) or self.kind not in UNMET_CLASSES:
            raise PlanningInputError(f"{self.kind!r} is not a cash class of the program")
        _day_index(self.day, "obligation day")
        object.__setattr__(self, "amount", _non_negative(self.amount, "obligation amount"))
        if not (isinstance(self.counterparty, str) and self.counterparty.strip()):
            raise PlanningInputError("an obligation names its counterparty")

    @property
    def rank(self) -> int:
        """Rank of the class in the settlement order."""
        return self.kind.rank

    @property
    def in_securities_window(self) -> bool:
        """True for a class paid in the securities window."""
        return self.kind in WINDOW_CLASSES


@dataclass(frozen=True, slots=True)
class KnownInflow:
    """Cash known to reach free cash on a planning day.

    Attributes:
        position: Where in the day it arrives.
        day: Planning day ``h``.
        amount: Amount, USD millions, non-negative.
        source: What it is, for example ``"sale_settlement"`` or ``"variation_margin"``.
    """

    position: InflowPosition
    day: int
    amount: float
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.position, InflowPosition):
            raise PlanningInputError(f"invalid inflow position {self.position!r}")
        _day_index(self.day, "inflow day")
        object.__setattr__(self, "amount", _non_negative(self.amount, "inflow amount"))
        if not (isinstance(self.source, str) and self.source.strip()):
            raise PlanningInputError("an inflow names its source")


@dataclass(frozen=True, slots=True)
class CouponFlow:
    """A coupon paid on a planning day at the securities window.

    The fund receives ``per_unit * (entitled_units - S)``, with ``S`` the quantity of the
    line sold or unwound on planning days ``0 ... forgone_through``: a sale settling before
    the record of the coupon passes it to the buyer.

    Attributes:
        line: Security line.
        day: Planning day ``h`` of payment.
        per_unit: Coupon per unit, USD millions.
        entitled_units: Units entitled at the decision, every location included, line units.
        forgone_through: Last planning day whose sales forgo the coupon; -1 when none does.
    """

    line: str
    day: int
    per_unit: float
    entitled_units: float
    forgone_through: int = -1

    def __post_init__(self) -> None:
        if not (isinstance(self.line, str) and self.line.strip()):
            raise PlanningInputError("a coupon names its line")
        _day_index(self.day, "coupon day")
        object.__setattr__(self, "per_unit", _non_negative(self.per_unit, "coupon per unit"))
        object.__setattr__(
            self, "entitled_units", _non_negative(self.entitled_units, "entitled units")
        )
        forgone = self.forgone_through
        if isinstance(forgone, bool) or not isinstance(forgone, int) or forgone < -1:
            raise PlanningInputError(f"invalid forgone_through {forgone!r}")
        if forgone >= self.day:
            raise PlanningInputError("a sale on or after the coupon day cannot forgo it")


class DayZeroCoverage(StrEnum):
    """Form of the day-0 coverage row at a location.

    Write ``E`` for the amount secured (``secured_requirement[j][0]``), ``vK`` for the cash
    collateral held at its valuation and ``s`` for the existing surplus
    (``PlanningInputs.existing_surplus(j, 0)``; ``-s`` is the deficit when negative).
    """

    CALLED = "called"
    """A deficit is called today: right-hand side ``E - vK + CUSHION``; the unmet part is
    at most the deficit plus ``CUSHION``; securities pledged today are the election and
    ``cash_delivered[j,0]`` the cash part."""
    IMPOSED = "imposed"
    """No deficit: right-hand side ``E - vK + min(CUSHION, s)``; no unmet part; new draws
    are covered by collateral delivered with them."""
    RELAXED = "relaxed"
    """A deficit below the call threshold, not cured: right-hand side ``E - vK - deficit``
    (coverage is not reduced); no unmet part; no draw, substitution or cash delivery at the
    location today."""
    CURE = "cure"
    """A deficit below the call threshold, cured so that draws or substitutions may be
    made: right-hand side ``E - vK + CUSHION``; no unmet part; no cash delivery."""


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise PlanningInputError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise PlanningInputError(f"{name} must be finite, got {value!r}")
    return number


def _non_negative(value: object, name: str) -> float:
    number = _finite(value, name)
    if number < 0.0:
        raise PlanningInputError(f"{name} must be non-negative, got {number!r}")
    return number


def _fraction(value: object, name: str) -> float:
    number = _finite(value, name)
    if not 0.0 <= number <= 1.0:
        raise PlanningInputError(f"{name} must lie in [0, 1], got {number!r}")
    return number


def _day_index(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PlanningInputError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _vector(
    values: Sequence[float], length: int, name: str, *, check: str = "non_negative"
) -> tuple[float, ...]:
    items = tuple(values)
    if len(items) != length:
        raise PlanningInputError(f"{name} has {len(items)} entries, expected {length}")
    if check == "fraction":
        return tuple(_fraction(v, f"{name}[{k}]") for k, v in enumerate(items))
    if check == "finite":
        return tuple(_finite(v, f"{name}[{k}]") for k, v in enumerate(items))
    return tuple(_non_negative(v, f"{name}[{k}]") for k, v in enumerate(items))


def _matrix(
    values: Sequence[Sequence[float]],
    shape: tuple[int, int],
    name: str,
    *,
    check: str = "non_negative",
) -> tuple[tuple[float, ...], ...]:
    rows = tuple(values)
    if len(rows) != shape[0]:
        raise PlanningInputError(f"{name} has {len(rows)} rows, expected {shape[0]}")
    return tuple(_vector(row, shape[1], f"{name}[{k}]", check=check) for k, row in enumerate(rows))


def _optional_limit(value: float | None, name: str) -> float | None:
    return None if value is None else _non_negative(value, name)


@dataclass(frozen=True, slots=True)
class PlanningInputs:
    """Everything the rolling-horizon program reads at one decision.

    Prices are the last close; funding terms not yet notified, the liquidation cost and the
    sale limit in force today stay as they are over the plan (or as the declared
    sensitivity sets them); covariance is the full-sample one. Nothing later than the
    observation of the decision enters.

    Attributes:
        day: Decision day ``t`` on the business-day grid.
        days: Grid days of the planning days ``h = 0 ... n - 1``: ``t, t + 1, ...``,
            truncated at the horizon; ``1 <= n <= MAX_PLANNING_DAYS``.
        calendar_days: ``[h]`` calendar days from planning day ``h`` to the next business
            day, over which interest and fees accrue.
        securities: Security lines in canonical order: Treasuries by residual maturity,
            shortest first, then the equity line.
        equity_line: The equity line, the last of ``securities``.
        locations: Collateral locations in canonical order: repo pool, standby pool, then
            the custodian of every dealer whose agreement is open, in configuration order.
        prices: ``[i]`` dirty value of one unit at the previous close, USD millions.
        haircuts: ``[i][j][h]`` haircut of line ``i`` at location ``j`` on planning day
            ``h`` (one minus its valuation percentage), with every change already notified;
            1.0 where the line is not eligible.
        eligible: ``[i][j]`` whether line ``i`` is eligible at location ``j``.
        cash_valuation: ``[j]`` valuation percentage of cash collateral at location ``j``.
        equity_max_share: Largest share of the standby principal drawn that equity after
            haircut may cover.
        free_quantity: ``[i]`` free quantity at the decision, not reserved for sale and not
            claimed, line units.
        pledged_quantity: ``[i][j]`` unflagged quantity at location ``j`` counted as
            collateral at the decision (released and sold-flagged quantities excluded),
            line units.
        becoming_free: ``[i][h]`` quantity released before the decision (or released by
            contract) that becomes free on planning day ``h``, line units.
        release_lag: Business days from a release request to the day the collateral is
            free; 0 frees it at the request.
        secured_requirement: ``[j][h]`` amount secured at location ``j`` on planning day
            ``h`` other than incremental and standby principal (which the balance variables
            carry): at the repo pool overnight and term principal outstanding after the
            day's payments and accrued interest on every repo tranche and incremental
            borrowing; at the standby pool accrued standby interest; at a custodian the
            independent amount required, with any multiplier notified. When a deficit is
            called at ``j`` on day 0 it is set so that ``topup_bound(j, 0)`` equals the
            notified deficit.
        cash_collateral: ``[j]`` cash collateral held at location ``j`` at the decision, net
            of cash released and not yet paid, before today's deficit payments.
        call_threshold: ``[j]`` deficit at or above which a call is made.
        called: ``[j]`` whether a coverage deficit is called at location ``j`` today.
        existing_incremental: Incremental principal outstanding at the decision, before
            today's roll.
        existing_standby: Standby principal drawn at the decision.
        rollover: ``[h]`` overnight rollover fraction (notified today for ``h = 0``,
            forecast after).
        availability: ``[h]`` uncommitted availability fraction (notified today for
            ``h = 0``, forecast after).
        overnight_principal: ``[h]`` overnight principal outstanding after the roll of
            planning day ``h``.
        tranche_principal_at_decision: ``[h]`` principal of every repo tranche (incremental
            borrowing excluded) outstanding at the decision of planning day ``h``, before
            its payments.
        lender_cap: Lender cap on repo principal outstanding, every tranche and incremental
            borrowing.
        incremental_capacity_today: New borrowing permitted today: availability times the
            headroom under the cap, as the common validator computes it.
        standby_in_force: Whether the standby commitment is in force, held over the plan.
        standby_available: Standby limit less the amount drawn at the decision.
        liquidation_cost: ``[i]`` liquidation cost in force today, fraction of value sold.
        sale_proceeds: ``[i][h]`` net proceeds of one unit sold on planning day ``h``, at
            the securities window of ``h + 1``: value at the last close excluding coupons
            retained, net of the liquidation cost.
        unwind_proceeds: ``[i][h]`` the same for one repo-pool unit unwound on day ``h``;
            zero for the equity line.
        sale_cost: ``[i][h]`` liquidation cost of one unit sold or unwound on day ``h``.
        equity_sale_room_today: Equity quantity that may still be sold today; None when no
            daily limit is in force.
        equity_daily_limit: Equity quantity that may be sold on each later planning day;
            None when no limit is in force.
        unwind_allowed: Whether pledged repo collateral may be unwound.
        substitution_allowed: Whether repo collateral may be substituted.
        unwind_due_classes: Classes of amounts due to the lender that unwind proceeds pay.
        obligations: Cash obligations known by class, day and counterparty: notified ones
            for ``h = 0`` (coverage deficits excluded: the coverage rows carry them) and
            forecasts after; none of ``GENERATED_CLASSES`` for ``h >= 1``.
        inflows: Cash known to arrive, by position and day; coupons excluded.
        coupons: Coupons paid on planning days.
        margin_outflow: ``[h]`` variation-margin outflow forecast for day ``h``; 0 for
            ``h = 0``, whose calls are notified obligations.
        margin_quantile: Quantile of the cumulative net margin flow used for the forecast.
        netting_credit: ``[h]`` cash received from dealers at the cash deadline that may
            fund payments to dealers at that deadline (same-cutoff netting), at most the
            amount due to dealers; 0 when off. The program lets it fund only the dealer
            payments it makes (``deadline_own_cash``).
        incremental_interest: ``[h]`` interest per USD million of incremental principal
            outstanding after day ``h``, paid at 6c of day ``h + 1``.
        standby_interest: ``[h]`` interest per USD million of standby principal drawn after
            day ``h``, paid at 6c of day ``h + 1``.
        commitment_fee_accrual: ``[h]`` commitment fee accruing per USD million undrawn from
            day ``h`` to the next business day.
        commitment_fee_reduction: ``[h][s]`` reduction of the commitment fee due on planning
            day ``h`` per USD million drawn on planning day ``s``; zero unless ``s < h``.
        opening_free_cash: Free cash at the decision, before the securities window.
        unwind_accrual: Interest accruing on repo debt from the decision day to the
            settlement day of today's unwinds, which their acceptance test adds to the
            amount secured.
        unwind_credit: Largest reduction of the repo amount secured that the net proceeds
            of today's unwinds are certain to make in full, in the configured application
            order: the proceeds reduce it one for one up to this amount; ``math.inf`` when
            every unit of proceeds reduces it.
    """

    day: int
    days: tuple[int, ...]
    calendar_days: tuple[int, ...]
    securities: tuple[str, ...]
    equity_line: str
    locations: tuple[Location, ...]
    prices: tuple[float, ...]
    haircuts: tuple[tuple[tuple[float, ...], ...], ...]
    eligible: tuple[tuple[bool, ...], ...]
    cash_valuation: tuple[float, ...]
    equity_max_share: float
    free_quantity: tuple[float, ...]
    pledged_quantity: tuple[tuple[float, ...], ...]
    becoming_free: tuple[tuple[float, ...], ...]
    release_lag: int
    secured_requirement: tuple[tuple[float, ...], ...]
    cash_collateral: tuple[float, ...]
    call_threshold: tuple[float, ...]
    called: tuple[bool, ...]
    existing_incremental: float
    existing_standby: float
    rollover: tuple[float, ...]
    availability: tuple[float, ...]
    overnight_principal: tuple[float, ...]
    tranche_principal_at_decision: tuple[float, ...]
    lender_cap: float
    incremental_capacity_today: float
    standby_in_force: bool
    standby_available: float
    liquidation_cost: tuple[float, ...]
    sale_proceeds: tuple[tuple[float, ...], ...]
    unwind_proceeds: tuple[tuple[float, ...], ...]
    sale_cost: tuple[tuple[float, ...], ...]
    equity_sale_room_today: float | None
    equity_daily_limit: float | None
    unwind_allowed: bool
    substitution_allowed: bool
    unwind_due_classes: frozenset[ObligationKind]
    obligations: tuple[KnownObligation, ...]
    inflows: tuple[KnownInflow, ...]
    coupons: tuple[CouponFlow, ...]
    margin_outflow: tuple[float, ...]
    margin_quantile: float
    netting_credit: tuple[float, ...]
    incremental_interest: tuple[float, ...]
    standby_interest: tuple[float, ...]
    commitment_fee_accrual: tuple[float, ...]
    commitment_fee_reduction: tuple[tuple[float, ...], ...]
    opening_free_cash: float
    unwind_accrual: float = 0.0
    unwind_credit: float = math.inf

    def __post_init__(self) -> None:
        self._check_axes()
        self._check_securities()
        self._check_locations()
        self._check_funding()
        self._check_flows()

    # Validation -------------------------------------------------------------------------

    def _set(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)

    def _check_axes(self) -> None:
        _day_index(self.day, "day")
        days = tuple(self.days)
        if not 1 <= len(days) <= MAX_PLANNING_DAYS:
            raise PlanningInputError(f"a plan has 1 to {MAX_PLANNING_DAYS} days, got {len(days)}")
        if days != tuple(range(self.day, self.day + len(days))):
            raise PlanningInputError("planning days run consecutively from the decision day")
        self._set("days", days)
        calendar = tuple(self.calendar_days)
        if len(calendar) != len(days) or not all(
            isinstance(c, int) and not isinstance(c, bool) and c >= 1 for c in calendar
        ):
            raise PlanningInputError("calendar_days holds one positive integer per day")
        self._set("calendar_days", calendar)
        lag = self.release_lag
        if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
            raise PlanningInputError(f"invalid release lag {lag!r}")

    def _check_securities(self) -> None:
        securities = tuple(self.securities)
        if not securities or len(set(securities)) != len(securities):
            raise PlanningInputError("securities are distinct and at least one")
        for line in securities:
            try:
                _key(line)
            except ProgramError as error:
                raise PlanningInputError(str(error)) from None
        if securities[-1] != self.equity_line:
            raise PlanningInputError("the equity line is the last security")
        self._set("securities", securities)
        ns, n = len(securities), self.n
        self._set("prices", _vector(self.prices, ns, "prices"))
        self._set("free_quantity", _vector(self.free_quantity, ns, "free_quantity"))
        self._set("becoming_free", _matrix(self.becoming_free, (ns, n), "becoming_free"))
        self._set("liquidation_cost", _vector(self.liquidation_cost, ns, "liquidation_cost"))
        for name in ("sale_proceeds", "unwind_proceeds", "sale_cost"):
            self._set(name, _matrix(getattr(self, name), (ns, n), name))
        if any(v != 0.0 for v in self.unwind_proceeds[-1]):
            raise PlanningInputError("the equity line cannot be unwound")

    def _check_locations(self) -> None:
        locations = tuple(self.locations)
        if len(set(locations)) != len(locations):
            raise PlanningInputError("locations are distinct")
        for location in locations:
            try:
                location_token(location)
            except ProgramError as error:
                raise PlanningInputError(str(error)) from None
        kinds = [loc.kind for loc in locations]
        expected = sorted(
            kinds, key=lambda k: (k is not LocationKind.REPO_POOL, k is LocationKind.CUSTODIAN)
        )
        if kinds != expected or kinds.count(LocationKind.REPO_POOL) > 1:
            raise PlanningInputError("locations run repo pool, standby pool, then custodians")
        if kinds.count(LocationKind.STANDBY_POOL) > 1:
            raise PlanningInputError("at most one standby pool")
        self._set("locations", locations)
        ns, nl, n = len(self.securities), len(locations), self.n
        haircuts = tuple(self.haircuts)
        if len(haircuts) != ns:
            raise PlanningInputError(f"haircuts has {len(haircuts)} lines, expected {ns}")
        self._set(
            "haircuts",
            tuple(
                _matrix(per_line, (nl, n), f"haircuts[{i}]", check="fraction")
                for i, per_line in enumerate(haircuts)
            ),
        )
        eligible = tuple(tuple(row) for row in self.eligible)
        if len(eligible) != ns or any(len(row) != nl for row in eligible):
            raise PlanningInputError("eligible is [security][location]")
        if not all(isinstance(flag, bool) for row in eligible for flag in row):
            raise PlanningInputError("eligible holds booleans")
        for i, row in enumerate(eligible):
            for j, flag in enumerate(row):
                if not flag and any(h != 1.0 for h in self.haircuts[i][j]):
                    raise PlanningInputError("an ineligible line carries a haircut of 1.0")
                if flag and any(h >= 1.0 for h in self.haircuts[i][j]):
                    raise PlanningInputError("an eligible line carries a haircut below 1.0")
                if i == ns - 1 and flag and locations[j].kind is not LocationKind.STANDBY_POOL:
                    raise PlanningInputError("equity is eligible only in the standby pool")
        self._set("eligible", eligible)
        self._set(
            "cash_valuation", _vector(self.cash_valuation, nl, "cash_valuation", check="fraction")
        )
        self._set("equity_max_share", _fraction(self.equity_max_share, "equity_max_share"))
        self._set("pledged_quantity", _matrix(self.pledged_quantity, (ns, nl), "pledged_quantity"))
        for i in range(ns):
            for j in range(nl):
                if not eligible[i][j] and self.pledged_quantity[i][j] != 0.0:
                    raise PlanningInputError("an ineligible line is not counted as collateral")
        self._set(
            "secured_requirement",
            _matrix(self.secured_requirement, (nl, n), "secured_requirement"),
        )
        self._set("cash_collateral", _vector(self.cash_collateral, nl, "cash_collateral"))
        self._set("call_threshold", _vector(self.call_threshold, nl, "call_threshold"))
        called = tuple(self.called)
        if len(called) != nl or not all(isinstance(c, bool) for c in called):
            raise PlanningInputError("called holds one boolean per location")
        self._set("called", called)

    def _check_funding(self) -> None:
        n = self.n
        self._set(
            "existing_incremental",
            _non_negative(self.existing_incremental, "existing_incremental"),
        )
        self._set("existing_standby", _non_negative(self.existing_standby, "existing_standby"))
        self._set("rollover", _vector(self.rollover, n, "rollover", check="fraction"))
        self._set("availability", _vector(self.availability, n, "availability", check="fraction"))
        self._set(
            "overnight_principal", _vector(self.overnight_principal, n, "overnight_principal")
        )
        self._set(
            "tranche_principal_at_decision",
            _vector(self.tranche_principal_at_decision, n, "tranche_principal_at_decision"),
        )
        self._set("lender_cap", _non_negative(self.lender_cap, "lender_cap"))
        self._set(
            "incremental_capacity_today",
            _non_negative(self.incremental_capacity_today, "incremental_capacity_today"),
        )
        if not isinstance(self.standby_in_force, bool):
            raise PlanningInputError("standby_in_force is a boolean")
        self._set("standby_available", _non_negative(self.standby_available, "standby_available"))
        self._set(
            "equity_sale_room_today",
            _optional_limit(self.equity_sale_room_today, "equity_sale_room_today"),
        )
        self._set(
            "equity_daily_limit", _optional_limit(self.equity_daily_limit, "equity_daily_limit")
        )
        if (self.equity_sale_room_today is None) != (self.equity_daily_limit is None):
            raise PlanningInputError(
                "a daily equity sale limit is in force today and after, or not at all"
            )
        for flag in ("unwind_allowed", "substitution_allowed"):
            if not isinstance(getattr(self, flag), bool):
                raise PlanningInputError(f"{flag} is a boolean")
        scope = frozenset(self.unwind_due_classes)
        if not scope <= frozenset(WINDOW_CLASSES):
            raise PlanningInputError("unwind proceeds pay amounts of the securities window only")
        self._set("unwind_due_classes", scope)

    def _check_flows(self) -> None:
        n = self.n
        obligations = tuple(self.obligations)
        for obligation in obligations:
            if not isinstance(obligation, KnownObligation):
                raise PlanningInputError("obligations hold KnownObligation values")
            if obligation.day >= n:
                raise PlanningInputError(f"obligation on day {obligation.day} beyond the plan")
            if obligation.day >= 1 and obligation.kind in GENERATED_CLASSES:
                raise PlanningInputError(
                    f"{obligation.kind} after day 0 is generated from the balances"
                )
        self._set("obligations", obligations)
        inflows = tuple(self.inflows)
        for inflow in inflows:
            if not isinstance(inflow, KnownInflow) or inflow.day >= n:
                raise PlanningInputError("inflows hold KnownInflow values within the plan")
        self._set("inflows", inflows)
        coupons = tuple(self.coupons)
        for coupon in coupons:
            if not isinstance(coupon, CouponFlow) or coupon.day >= n:
                raise PlanningInputError("coupons hold CouponFlow values within the plan")
            if coupon.line not in self.securities[:-1]:
                raise PlanningInputError(f"coupon on {coupon.line!r}, not a Treasury")
        self._set("coupons", coupons)
        margin = _vector(self.margin_outflow, n, "margin_outflow")
        if margin[0] != 0.0:
            raise PlanningInputError("day-0 margin is carried by the notified obligations")
        self._set("margin_outflow", margin)
        quantile = _finite(self.margin_quantile, "margin_quantile")
        if not 0.0 < quantile < 1.0:
            raise PlanningInputError("margin_quantile lies in (0, 1)")
        self._set("margin_quantile", quantile)
        self._set("netting_credit", _vector(self.netting_credit, n, "netting_credit"))
        for name in ("incremental_interest", "standby_interest", "commitment_fee_accrual"):
            self._set(name, _vector(getattr(self, name), n, name))
        reduction = _matrix(self.commitment_fee_reduction, (n, n), "commitment_fee_reduction")
        if any(reduction[h][s] != 0.0 for h in range(n) for s in range(h, n)):
            raise PlanningInputError("a draw reduces only fees due on later planning days")
        self._set("commitment_fee_reduction", reduction)
        self._set("opening_free_cash", _non_negative(self.opening_free_cash, "opening_free_cash"))
        self._set("unwind_accrual", _non_negative(self.unwind_accrual, "unwind_accrual"))
        credit = self.unwind_credit
        if isinstance(credit, bool) or not isinstance(credit, int | float):
            raise PlanningInputError(f"unwind_credit must be a number, got {credit!r}")
        if math.isnan(credit) or credit < 0.0:
            raise PlanningInputError(f"unwind_credit must be non-negative, got {credit!r}")
        self._set("unwind_credit", float(credit))
        for j, location in enumerate(self.locations):
            if self.called[j] and self.topup_bound(location, 0) <= 0.0:
                raise PlanningInputError(
                    f"a deficit is called at {location.label()} but none exists"
                )

    # Shape ------------------------------------------------------------------------------

    @property
    def n(self) -> int:
        """Planning days."""
        return len(self.days)

    @property
    def treasuries(self) -> tuple[str, ...]:
        """Security lines other than the equity line."""
        return self.securities[:-1]

    def security_index(self, line: str) -> int:
        """Index of a security line.

        Raises:
            PlanningInputError: If the line is not a security of the plan.
        """
        try:
            return self.securities.index(line)
        except ValueError:
            raise PlanningInputError(f"{line!r} is not a security of the plan") from None

    def location_index(self, location: Location) -> int:
        """Index of a location.

        Raises:
            PlanningInputError: If the location is not one of the plan.
        """
        try:
            return self.locations.index(location)
        except ValueError:
            raise PlanningInputError(f"{location.label()} is not a location of the plan") from None

    def has_location(self, location: Location) -> bool:
        """Whether the location is one of the plan."""
        return location in self.locations

    def haircut(self, line: str, location: Location, h: int) -> float:
        """Haircut of a line at a location on planning day ``h``."""
        return self.haircuts[self.security_index(line)][self.location_index(location)][h]

    def unit_collateral_value(self, line: str, location: Location, h: int) -> float:
        """``p (1 - haircut)`` of one unit at a location on day ``h``, USD millions."""
        return self.prices[self.security_index(line)] * (1.0 - self.haircut(line, location, h))

    # Flows ------------------------------------------------------------------------------

    def obligation_amount(self, kind: ObligationKind, h: int) -> float:
        """Total known amount of a class due on day ``h``, USD millions."""
        return math.fsum(o.amount for o in self.obligations if o.kind is kind and o.day == h)

    def inflow_amount(self, position: InflowPosition, h: int) -> float:
        """Total known inflow at a position on day ``h``, USD millions."""
        return math.fsum(i.amount for i in self.inflows if i.position is position and i.day == h)

    def lender_dues_data(self, h: int) -> float:
        """Known amounts due on day ``h`` of the classes unwind proceeds pay, USD millions."""
        return math.fsum(
            o.amount for o in self.obligations if o.day == h and o.kind in self.unwind_due_classes
        )

    def equity_sale_bound(self, h: int) -> float | None:
        """Equity quantity that may be sold on day ``h`` (today's room for ``h = 0``,
        lowered by the cushion); None when no limit is in force."""
        if self.equity_sale_room_today is None or self.equity_daily_limit is None:
            return None
        if h == 0:
            return max(self.equity_sale_room_today - CUSHION, 0.0)
        return self.equity_daily_limit

    # Coverage with no new action --------------------------------------------------------

    def incremental_runoff(self, h: int) -> float:
        """Existing incremental principal outstanding after day ``h`` with no new borrowing:
        ``existing * product of availability[0..h]``."""
        balance = self.existing_incremental
        for s in range(h + 1):
            balance *= self.availability[s]
        return balance

    def standby_repaid(self, h: int) -> float:
        """Standby principal repaid on day ``h``: the known standby-principal obligations."""
        return self.obligation_amount(ObligationKind.STANDBY_PRINCIPAL, h)

    def standby_runoff(self, h: int) -> float:
        """Existing standby principal drawn after day ``h`` with no new draw."""
        repaid = math.fsum(self.standby_repaid(s) for s in range(h + 1))
        return max(self.existing_standby - repaid, 0.0)

    def no_action_secured(self, location: Location, h: int) -> float:
        """Amount secured at a location on day ``h`` with no new action: the requirement
        plus, at the repo pool, the incremental run-off and, at the standby pool, the
        standby run-off."""
        j = self.location_index(location)
        secured = self.secured_requirement[j][h]
        if location.kind is LocationKind.REPO_POOL:
            secured += self.incremental_runoff(h)
        elif location.kind is LocationKind.STANDBY_POOL:
            secured += self.standby_runoff(h)
        return secured

    def existing_collateral_value(self, location: Location, h: int) -> float:
        """Collateral value at a location on day ``h`` of the quantities pledged at the
        decision, at the day's haircuts; equity in the standby pool counted at most its
        share of the standby run-off. Cash collateral excluded."""
        j = self.location_index(location)
        treasury = math.fsum(
            self.pledged_quantity[i][j] * self.prices[i] * (1.0 - self.haircuts[i][j][h])
            for i in range(len(self.treasuries))
            if self.eligible[i][j]
        )
        e = len(self.securities) - 1
        equity = 0.0
        if self.eligible[e][j]:
            value = self.pledged_quantity[e][j] * self.prices[e] * (1.0 - self.haircuts[e][j][h])
            equity = min(value, self.equity_max_share * self.standby_runoff(h))
        return treasury + equity

    def existing_surplus(self, location: Location, h: int) -> float:
        """Collateral with no new action, cash at its valuation included, less the amount
        secured with no new action; negative for a deficit."""
        j = self.location_index(location)
        cash = self.cash_valuation[j] * self.cash_collateral[j]
        return (
            self.existing_collateral_value(location, h) + cash - self.no_action_secured(location, h)
        )

    def topup_bound(self, location: Location, h: int) -> float:
        """Bound on a top-up the fund cannot meet at a location on day ``h``: the deficit
        with no new action, ``max(-existing_surplus, 0)``."""
        return max(-self.existing_surplus(location, h), 0.0)

    def curable(self, location: Location) -> bool:
        """Whether free eligible Treasuries can cure today's deficit at a location with the
        cushion: their value after haircut is at least the deficit plus ``CUSHION``."""
        j = self.location_index(location)
        value = math.fsum(
            self.free_quantity[i] * self.prices[i] * (1.0 - self.haircuts[i][j][0])
            for i in range(len(self.treasuries))
            if self.eligible[i][j]
        )
        return value >= self.topup_bound(location, 0) + CUSHION

    def unwind_test_surplus(self) -> float | None:
        """Surplus of the acceptance test of today's unwinds with no action: the repo pool
        at the decision, valued at the haircuts of planning day 1, with its cash collateral
        and, where a deficit is called today, the deficit and the cushion counted as
        delivered (the test counts the cash part of today's deficit as paid, and the
        program's day-0 coverage carries the unmet part of it), less the amount secured
        today, the incremental run-off and the interest accruing to the settlement day;
        None when no unwind can be made today (no repo pool, unwinds not allowed, or a
        one-day plan)."""
        if (
            self.n < 2
            or not self.unwind_allowed
            or not self.has_location(REPO_POOL)
            or not self.treasuries
        ):
            return None
        j = self.location_index(REPO_POOL)
        value = math.fsum(
            self.pledged_quantity[i][j] * self.prices[i] * (1.0 - self.haircuts[i][j][1])
            for i in range(len(self.treasuries))
            if self.eligible[i][j]
        )
        counted = self.topup_bound(REPO_POOL, 0) + CUSHION if self.called[j] else 0.0
        return math.fsum(
            (
                value,
                self.cash_valuation[j] * self.cash_collateral[j],
                counted,
                -self.incremental_runoff(0),
                -self.secured_requirement[j][0],
                -self.unwind_accrual,
            )
        )

    def unwind_acceptance_imposed(self) -> bool:
        """Whether today's unwinds are allowed, under their acceptance test: the test holds
        with no action. Otherwise today's unwinds are not made (``day_zero_blocked``): a
        pool short at the settlement day's haircut admits an unwind only when the unwind
        itself, or a cure delivered with it, restores coverage, a choice the program does
        not enumerate."""
        surplus = self.unwind_test_surplus()
        return surplus is not None and surplus >= 0.0

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        record: dict[str, PlainValue] = {}
        for item in dataclasses.fields(self):
            value = getattr(self, item.name)
            record[item.name] = _plain(value)
        return record


def _plain(value: object) -> PlainValue:
    if isinstance(value, Location):
        return location_token(value)
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, KnownObligation | KnownInflow | CouponFlow):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, frozenset):
        items: list[PlainValue] = [str(_plain(v)) for v in value]
        return sorted(items, key=str)
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise PlanningInputError(f"cannot record {value!r}")


# Day-0 coverage modes -------------------------------------------------------------------

DRAW_LOCATIONS: Final = (REPO_POOL, STANDBY_POOL)
"""Locations at which new borrowing is secured."""


def cure_candidates(inputs: PlanningInputs) -> tuple[Location, ...]:
    """Draw locations of the plan with a deficit below the call threshold today that free
    eligible Treasuries can cure, in location order."""
    return tuple(
        location
        for location in DRAW_LOCATIONS
        if inputs.has_location(location)
        and not inputs.called[inputs.location_index(location)]
        and inputs.topup_bound(location, 0) > 0.0
        and inputs.curable(location)
    )


def day_zero_modes(
    inputs: PlanningInputs, cure: Iterable[Location] = ()
) -> Mapping[Location, DayZeroCoverage]:
    """Form of the day-0 coverage row at every location: ``CALLED`` where a deficit is
    called; ``IMPOSED`` where there is no deficit; ``CURE`` at the locations of ``cure``
    with a deficit below the threshold; ``RELAXED`` at the others.

    Raises:
        PlanningInputError: If a location of ``cure`` is not a cure candidate.
    """
    chosen = frozenset(cure)
    candidates = frozenset(cure_candidates(inputs))
    if not chosen <= candidates:
        raise PlanningInputError("a location to cure is not a cure candidate")
    modes: dict[Location, DayZeroCoverage] = {}
    for j, location in enumerate(inputs.locations):
        if inputs.called[j]:
            modes[location] = DayZeroCoverage.CALLED
        elif inputs.topup_bound(location, 0) <= 0.0:
            modes[location] = DayZeroCoverage.IMPOSED
        elif location in chosen:
            modes[location] = DayZeroCoverage.CURE
        else:
            modes[location] = DayZeroCoverage.RELAXED
    return MappingProxyType(modes)


def coverage_rhs(
    inputs: PlanningInputs, location: Location, h: int, mode: DayZeroCoverage
) -> float:
    """Right-hand side of ``coverage[location,h]``, whose left-hand side is the collateral
    counted from ``held``, ``equity_counted`` and ``cash_delivered`` (cumulative, at the
    cash valuation) less the balance secured there plus ``unmet_cover``.

    ``E - vK`` for ``h >= 1``; on day 0 ``E - vK + CUSHION`` for ``CALLED`` and ``CURE`` and
    ``E - vK + min(CUSHION, s)`` for ``IMPOSED`` and ``RELAXED``, with ``s`` the existing
    surplus. ``mode`` is ignored for ``h >= 1``.
    """
    j = inputs.location_index(location)
    base = inputs.secured_requirement[j][h] - inputs.cash_valuation[j] * inputs.cash_collateral[j]
    if h >= 1:
        return base
    if mode in (DayZeroCoverage.CALLED, DayZeroCoverage.CURE):
        return base + CUSHION
    return base + min(CUSHION, inputs.existing_surplus(location, 0))


def cover_unmet_bound(
    inputs: PlanningInputs, location: Location, h: int, mode: DayZeroCoverage
) -> float:
    """Upper bound of ``unmet_cover[location,h]``: ``topup_bound`` for ``h >= 1``; on day 0
    the called deficit plus ``CUSHION`` for ``CALLED`` and zero otherwise."""
    if h >= 1:
        return inputs.topup_bound(location, h)
    if mode is DayZeroCoverage.CALLED:
        return inputs.topup_bound(location, 0) + CUSHION
    return 0.0


def day_zero_blocked(
    inputs: PlanningInputs, modes: Mapping[Location, DayZeroCoverage]
) -> frozenset[str]:
    """Day-0 action variables fixed at zero by the coverage modes: cash delivery wherever no
    deficit is called; at a ``RELAXED`` repo pool new borrowing and substitution; at a
    ``RELAXED`` standby pool new draws. Unwinds of today are fixed at zero when their
    acceptance test is not imposed (``PlanningInputs.unwind_acceptance_imposed``)."""
    blocked: set[str] = set()
    if not inputs.unwind_acceptance_imposed():
        blocked.update(unwind_name(line, 0) for line in inputs.treasuries)
    for location in inputs.locations:
        mode = modes[location]
        if mode is not DayZeroCoverage.CALLED:
            blocked.add(cash_delivered_name(location, 0))
        if mode is not DayZeroCoverage.RELAXED:
            continue
        if location == REPO_POOL:
            blocked.add(borrow_name(0))
            for line in inputs.treasuries:
                blocked.add(substitute_in_name(line, 0))
                blocked.add(substitute_out_name(line, 0))
        elif location == STANDBY_POOL:
            blocked.add(draw_name(0))
    return frozenset(blocked)


# Declared order -------------------------------------------------------------------------


def day_variable_names(inputs: PlanningInputs, h: int) -> tuple[str, ...]:
    """Variables of planning day ``h`` in declared order."""
    names: list[str] = []
    for line in inputs.securities:
        names.extend(pledge_name(line, loc, h) for loc in inputs.locations)
    for line in inputs.securities:
        names.extend(held_name(line, loc, h) for loc in inputs.locations)
    names.extend(free_name(line, h) for line in inputs.securities)
    names.extend(sell_name(line, h) for line in inputs.securities)
    names.extend(unwind_name(line, h) for line in inputs.treasuries)
    names.extend(substitute_in_name(line, h) for line in inputs.treasuries)
    names.extend(substitute_out_name(line, h) for line in inputs.treasuries)
    names.extend(cash_delivered_name(loc, h) for loc in inputs.locations)
    names.extend(
        (
            borrow_name(h),
            draw_name(h),
            incremental_balance_name(h),
            standby_balance_name(h),
            equity_counted_name(h),
            cash_window_name(h),
            cash_deadline_name(h),
        )
    )
    names.extend(unmet_name(kind, h) for kind in UNMET_CLASSES)
    names.extend(unmet_cover_name(loc, h) for loc in inputs.locations)
    return tuple(names)


def variable_names(inputs: PlanningInputs) -> tuple[str, ...]:
    """Every variable of the program in declared order: the variables of each planning day
    in turn, then ``buffer_units`` of every security."""
    names: list[str] = []
    for h in range(inputs.n):
        names.extend(day_variable_names(inputs, h))
    names.extend(buffer_units_name(line) for line in inputs.securities)
    return tuple(names)


def day_zero_action_names(inputs: PlanningInputs) -> tuple[str, ...]:
    """Day-0 action variables in declared order, the order of the tie-break weights."""
    names: list[str] = []
    for line in inputs.securities:
        names.extend(pledge_name(line, loc, 0) for loc in inputs.locations)
    names.extend(sell_name(line, 0) for line in inputs.securities)
    names.extend(unwind_name(line, 0) for line in inputs.treasuries)
    names.extend(substitute_in_name(line, 0) for line in inputs.treasuries)
    names.extend(substitute_out_name(line, 0) for line in inputs.treasuries)
    names.extend(cash_delivered_name(loc, 0) for loc in inputs.locations)
    names.extend((borrow_name(0), draw_name(0)))
    return tuple(names)


def new_funding_locations(inputs: PlanningInputs, h: int) -> tuple[Location, ...]:
    """Draw locations of the plan at which ``new_funding[location,h]`` is imposed: on
    planning days ``h >= 1``, those with a deficit with no new action
    (``topup_bound > 0``), where the unmet coverage of the day may be positive. Elsewhere
    the coverage row admits no unmet part, so new money is covered in full by it."""
    if h < 1:
        return ()
    return tuple(
        location
        for location in DRAW_LOCATIONS
        if inputs.has_location(location) and inputs.topup_bound(location, h) > 0.0
    )


def new_funding_share_imposed(inputs: PlanningInputs, location: Location) -> bool:
    """Whether ``new_funding_share[location,h]`` goes with ``new_funding[location,h]``: at
    the standby pool where the equity line is eligible."""
    if location != STANDBY_POOL:
        return False
    return inputs.eligible[len(inputs.securities) - 1][inputs.location_index(location)]


def unwind_acceptance_parts(inputs: PlanningInputs) -> tuple[str, ...]:
    """Rows of the unwind acceptance test in the program: none when the test is not
    imposed; the proceeds row, and the credit row when the credit is finite."""
    if not inputs.unwind_acceptance_imposed():
        return ()
    if math.isinf(inputs.unwind_credit):
        return UNWIND_ACCEPTANCE_PARTS[:1]
    return UNWIND_ACCEPTANCE_PARTS


def day_constraint_names(inputs: PlanningInputs, h: int) -> tuple[str, ...]:
    """Constraints of planning day ``h`` in declared order."""
    names: list[str] = []
    for line in inputs.securities:
        names.extend(location_row(line, loc, h) for loc in inputs.locations)
    names.extend(inventory_row(line, h) for line in inputs.securities)
    if inputs.has_location(REPO_POOL):
        names.extend(unwind_source_row(line, h) for line in inputs.treasuries)
    names.extend(
        (
            substitution_row(h),
            equity_value_row(h),
            equity_share_row(h),
            incremental_roll_row(h),
            standby_roll_row(h),
        )
    )
    if h >= 1:
        names.extend((borrow_capacity_row(h), standby_limit_row(h), unwind_application_row(h)))
    names.extend(coverage_row(loc, h) for loc in inputs.locations)
    for location in new_funding_locations(inputs, h):
        names.append(new_funding_row(location, h))
        if new_funding_share_imposed(inputs, location):
            names.append(new_funding_share_row(location, h))
    if h == 0:
        names.extend(unwind_acceptance_row(part) for part in unwind_acceptance_parts(inputs))
    names.extend((window_cash_row(h), deadline_payments_row(h)))
    if inputs.netting_credit[h] > 0.0:
        names.append(deadline_own_cash_row(h))
    names.append(deadline_cash_row(h))
    if h >= 1:
        names.extend(unmet_cap_row(kind, h) for kind in UNMET_CAP_CLASSES)
    return tuple(names)


def constraint_names(inputs: PlanningInputs) -> tuple[str, ...]:
    """Every constraint of the program before any hold row, in declared order: those of
    each planning day in turn, then ``buffer_end`` of every security, ``buffer_sellable`` of
    every security when ``n >= 2``, and ``buffer_sale_limit`` of the equity line when a
    daily equity sale limit is in force and ``n >= 2``."""
    names: list[str] = []
    for h in range(inputs.n):
        names.extend(day_constraint_names(inputs, h))
    names.extend(buffer_end_row(line) for line in inputs.securities)
    if inputs.n >= 2:
        names.extend(buffer_sellable_row(line) for line in inputs.securities)
        if inputs.equity_daily_limit is not None:
            names.append(buffer_sale_limit_row(inputs.equity_line))
    return tuple(names)


# Linear program -------------------------------------------------------------------------


class RowSense(StrEnum):
    """Sense of a constraint ``a x (sense) rhs``."""

    LE = "le"
    GE = "ge"
    EQ = "eq"


class ObjectiveSense(StrEnum):
    """Direction of a stage objective."""

    MINIMISE = "minimise"
    MAXIMISE = "maximise"


type Terms = tuple[tuple[int, float], ...]
"""Sparse coefficients ``(variable index, coefficient)``, indices strictly increasing,
coefficients finite and non-zero."""
_UNBOUNDED: Final = 2**62
"""Index bound used when terms are checked before the program's size is known."""


def _check_terms(terms: Iterable[tuple[int, float]], count: int, context: str) -> Terms:
    items = tuple((int(k), float(v)) for k, v in terms)
    previous = -1
    for k, v in items:
        if not 0 <= k < count:
            raise ProgramError(f"{context}: variable index {k} out of range")
        if k <= previous:
            raise ProgramError(f"{context}: variable indices must be strictly increasing")
        if not math.isfinite(v) or v == 0.0:
            raise ProgramError(f"{context}: coefficient {v!r} must be finite and non-zero")
        previous = k
    return items


def _check_range(terms: Terms, count: int, context: str) -> None:
    """Check that terms already checked by ``_check_terms`` (indices strictly increasing)
    refer to variables below ``count``: only the last index can be out of range first."""
    if terms and terms[-1][0] >= count:
        first = next(k for k, _ in terms if k >= count)
        raise ProgramError(f"{context}: variable index {first} out of range")


def _row_triplets(
    constraints: Sequence[Constraint], first_row: int
) -> tuple[IntArray, IntArray, FloatArray]:
    """Row indices (from ``first_row``), column indices and values of every coefficient of
    ``constraints``, row by row in order and by increasing column within a row."""
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for r, c in enumerate(constraints, start=first_row):
        for i, v in c.terms:
            rows.append(r)
            cols.append(i)
            vals.append(v)
    return (
        np.array(rows, dtype=np.int64),
        np.array(cols, dtype=np.int64),
        np.array(vals, dtype=np.float64),
    )


def _column_limits(variables: Sequence[Variable]) -> tuple[FloatArray, FloatArray]:
    """Lower and upper bounds of ``variables``, in order."""
    lower = np.array([v.lower for v in variables], dtype=np.float64)
    upper = np.array([v.upper for v in variables], dtype=np.float64)
    return lower, upper


def _row_limits(constraints: Sequence[Constraint]) -> tuple[FloatArray, FloatArray]:
    """Lower and upper activity bounds of ``constraints``, in order; ``-inf`` / ``inf``
    where a side is open."""
    lower = np.array(
        [-math.inf if c.sense is RowSense.LE else c.rhs for c in constraints], dtype=np.float64
    )
    upper = np.array(
        [math.inf if c.sense is RowSense.GE else c.rhs for c in constraints], dtype=np.float64
    )
    return lower, upper


@dataclass(frozen=True, slots=True)
class Variable:
    """A variable of the program.

    Attributes:
        name: Name, unique in the program.
        lower: Lower bound, finite.
        upper: Upper bound, at least ``lower``; ``math.inf`` for none.
    """

    name: str
    lower: float = 0.0
    upper: float = math.inf

    def __post_init__(self) -> None:
        if not (isinstance(self.name, str) and self.name):
            raise ProgramError("a variable has a name")
        if not math.isfinite(self.lower):
            raise ProgramError(f"{self.name}: lower bound must be finite")
        if math.isnan(self.upper) or self.upper < self.lower:
            raise ProgramError(f"{self.name}: bounds {self.lower!r} > {self.upper!r}")


@dataclass(frozen=True, slots=True)
class Constraint:
    """A constraint ``sum terms (sense) rhs``.

    Attributes:
        name: Name, unique in the program.
        sense: ``LE``, ``GE`` or ``EQ``.
        rhs: Right-hand side, finite.
        terms: Sparse coefficients by variable index.
    """

    name: str
    sense: RowSense
    rhs: float
    terms: Terms

    def __post_init__(self) -> None:
        if not (isinstance(self.name, str) and self.name):
            raise ProgramError("a constraint has a name")
        if not isinstance(self.sense, RowSense):
            raise ProgramError(f"{self.name}: invalid sense {self.sense!r}")
        if not math.isfinite(self.rhs):
            raise ProgramError(f"{self.name}: right-hand side must be finite")
        object.__setattr__(self, "terms", _check_terms(self.terms, _UNBOUNDED, self.name))

    def violation(self, activity: float) -> float:
        """How far ``activity`` lies outside the constraint, zero when it holds."""
        if self.sense is RowSense.LE:
            return max(activity - self.rhs, 0.0)
        if self.sense is RowSense.GE:
            return max(self.rhs - activity, 0.0)
        return abs(activity - self.rhs)


@dataclass(frozen=True, slots=True)
class StageObjective:
    """The objective of one stage of the lexicographic solve.

    Attributes:
        name: Stage name (``stage_names``).
        sense: Minimise or maximise.
        terms: Sparse coefficients by variable index.
        constant: Constant added to the objective.
    """

    name: str
    sense: ObjectiveSense
    terms: Terms
    constant: float = 0.0

    def __post_init__(self) -> None:
        if not (isinstance(self.name, str) and self.name):
            raise ProgramError("a stage objective has a name")
        if not isinstance(self.sense, ObjectiveSense):
            raise ProgramError(f"{self.name}: invalid sense {self.sense!r}")
        if not math.isfinite(self.constant):
            raise ProgramError(f"{self.name}: constant must be finite")
        object.__setattr__(self, "terms", _check_terms(self.terms, _UNBOUNDED, self.name))


FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class LinearProgram:
    """A linear program with named variables in a fixed order, named constraints and one
    objective per stage.

    Attributes:
        variables: Variables in declared order.
        constraints: Constraints in declared order.
        objectives: Stage objectives in solve order.

    Raises:
        ProgramError: If a name repeats or a term is malformed.
    """

    variables: tuple[Variable, ...]
    constraints: tuple[Constraint, ...]
    objectives: tuple[StageObjective, ...]
    _index: Mapping[str, int] = field(init=False, repr=False, compare=False)
    _rows: Mapping[str, int] = field(init=False, repr=False, compare=False)
    _stages: Mapping[str, int] = field(init=False, repr=False, compare=False)
    _triplets: tuple[IntArray, IntArray, FloatArray] | None = field(
        init=False, repr=False, compare=False
    )
    _columns: tuple[FloatArray, FloatArray] | None = field(init=False, repr=False, compare=False)
    _limits: tuple[FloatArray, FloatArray] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        variables = tuple(self.variables)
        constraints = tuple(self.constraints)
        objectives = tuple(self.objectives)
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "constraints", constraints)
        object.__setattr__(self, "objectives", objectives)
        index = {v.name: k for k, v in enumerate(variables)}
        if len(index) != len(variables):
            raise ProgramError("variable names repeat")
        rows = {c.name: k for k, c in enumerate(constraints)}
        if len(rows) != len(constraints):
            raise ProgramError("constraint names repeat")
        stages = {o.name: k for k, o in enumerate(objectives)}
        if len(stages) != len(objectives):
            raise ProgramError("stage names repeat")
        count = len(variables)
        for c in constraints:
            _check_range(c.terms, count, c.name)
        for o in objectives:
            _check_range(o.terms, count, o.name)
        object.__setattr__(self, "_index", MappingProxyType(index))
        object.__setattr__(self, "_rows", MappingProxyType(rows))
        object.__setattr__(self, "_stages", MappingProxyType(stages))
        object.__setattr__(self, "_triplets", None)
        object.__setattr__(self, "_columns", None)
        object.__setattr__(self, "_limits", None)

    # Lookup -----------------------------------------------------------------------------

    @property
    def variable_names(self) -> tuple[str, ...]:
        """Variable names in order."""
        return tuple(v.name for v in self.variables)

    @property
    def constraint_names(self) -> tuple[str, ...]:
        """Constraint names in order."""
        return tuple(c.name for c in self.constraints)

    @property
    def stage_names(self) -> tuple[str, ...]:
        """Stage names in solve order."""
        return tuple(o.name for o in self.objectives)

    def index(self, name: str) -> int:
        """Index of a variable.

        Raises:
            ProgramError: If no variable has that name.
        """
        try:
            return self._index[name]
        except KeyError:
            raise ProgramError(f"no variable {name!r}") from None

    def row_index(self, name: str) -> int:
        """Index of a constraint.

        Raises:
            ProgramError: If no constraint has that name.
        """
        try:
            return self._rows[name]
        except KeyError:
            raise ProgramError(f"no constraint {name!r}") from None

    def objective(self, name: str) -> StageObjective:
        """Objective of a stage.

        Raises:
            ProgramError: If no stage has that name.
        """
        try:
            return self.objectives[self._stages[name]]
        except KeyError:
            raise ProgramError(f"no stage {name!r}") from None

    def constraint(self, name: str) -> Constraint:
        """A constraint by name."""
        return self.constraints[self.row_index(name)]

    def variable(self, name: str) -> Variable:
        """A variable by name."""
        return self.variables[self.index(name)]

    # Evaluation -------------------------------------------------------------------------

    def _vector(self, values: Sequence[float]) -> Sequence[float]:
        if len(values) != len(self.variables):
            raise ProgramError(f"{len(values)} values for {len(self.variables)} variables")
        return values

    def row_activity(self, row: int | str, values: Sequence[float]) -> float:
        """``sum terms * values`` of a constraint, summed exactly (``math.fsum``)."""
        k = self.row_index(row) if isinstance(row, str) else row
        x = self._vector(values)
        return math.fsum(v * x[i] for i, v in self.constraints[k].terms)

    def objective_value(self, stage: str, values: Sequence[float]) -> float:
        """Value of a stage objective at ``values``, summed exactly."""
        x = self._vector(values)
        objective = self.objective(stage)
        return math.fsum((objective.constant, *(v * x[i] for i, v in objective.terms)))

    def values_by_name(self, values: Sequence[float]) -> Mapping[str, float]:
        """Values keyed by variable name."""
        x = self._vector(values)
        return MappingProxyType({v.name: float(x[k]) for k, v in enumerate(self.variables)})

    def values_in_order(self, values: Mapping[str, float]) -> tuple[float, ...]:
        """Values in variable order from values keyed by name.

        Raises:
            ProgramError: If a variable has no value or a name is unknown.
        """
        unknown = set(values) - set(self._index)
        if unknown:
            raise ProgramError(f"unknown variables {sorted(unknown)[:3]}")
        try:
            return tuple(float(values[v.name]) for v in self.variables)
        except KeyError as error:
            raise ProgramError(f"no value for {error.args[0]!r}") from None

    # Arrays for a solver ----------------------------------------------------------------

    def _column_arrays(self) -> tuple[FloatArray, FloatArray]:
        if self._columns is None:
            object.__setattr__(self, "_columns", _column_limits(self.variables))
        assert self._columns is not None
        return self._columns

    def _row_arrays(self) -> tuple[FloatArray, FloatArray]:
        if self._limits is None:
            object.__setattr__(self, "_limits", _row_limits(self.constraints))
        assert self._limits is not None
        return self._limits

    def column_bounds(self) -> tuple[FloatArray, FloatArray]:
        """Lower and upper bounds of the variables; ``inf`` for no upper bound."""
        lower, upper = self._column_arrays()
        return lower.copy(), upper.copy()

    def row_bounds(self) -> tuple[FloatArray, FloatArray]:
        """Lower and upper activity bounds of the constraints; ``-inf`` / ``inf`` where a
        side is open."""
        lower, upper = self._row_arrays()
        return lower.copy(), upper.copy()

    def coefficient_triplets(self) -> tuple[IntArray, IntArray, FloatArray]:
        """Every coefficient of the constraint matrix as ``(rows, columns, values)``, row by
        row in order and by increasing column within a row; copies."""
        rows, cols, vals = self._coefficients()
        return rows.copy(), cols.copy(), vals.copy()

    def _coefficients(self) -> tuple[IntArray, IntArray, FloatArray]:
        """Every coefficient of the constraint matrix as ``(rows, columns, values)``, row by
        row in order; computed once per program."""
        if self._triplets is None:
            object.__setattr__(self, "_triplets", _row_triplets(self.constraints, 0))
        assert self._triplets is not None
        return self._triplets

    def to_csc(self) -> tuple[IntArray, IntArray, FloatArray]:
        """Constraint matrix column-wise: ``(starts, row indices, values)``, rows of each
        column in increasing order, ``starts`` of length ``variables + 1``."""
        rows, cols, vals = self._coefficients()
        order = np.argsort(cols, kind="stable")
        starts = np.zeros(len(self.variables) + 1, dtype=np.int64)
        np.cumsum(np.bincount(cols, minlength=len(self.variables)), out=starts[1:])
        return starts, rows[order], vals[order]

    def objective_vector(self, stage: str) -> FloatArray:
        """Dense coefficient vector of a stage objective (the constant excluded)."""
        vector = np.zeros(len(self.variables), dtype=np.float64)
        for i, v in self.objective(stage).terms:
            vector[i] = v
        return vector

    # Transformations --------------------------------------------------------------------

    def permuted(
        self, variable_order: Sequence[int], constraint_order: Sequence[int]
    ) -> LinearProgram:
        """The same program with variables and constraints reordered: position ``k`` of the
        new program holds variable ``variable_order[k]`` and constraint
        ``constraint_order[k]`` of this one. Names, bounds, coefficients and objectives are
        unchanged.

        Raises:
            ProgramError: If an order is not a permutation.
        """
        if sorted(variable_order) != list(range(len(self.variables))):
            raise ProgramError("variable_order is not a permutation")
        if sorted(constraint_order) != list(range(len(self.constraints))):
            raise ProgramError("constraint_order is not a permutation")
        position = {old: new for new, old in enumerate(variable_order)}

        def remap(terms: Terms) -> Terms:
            return tuple(sorted((position[i], v) for i, v in terms))

        return LinearProgram(
            variables=tuple(self.variables[k] for k in variable_order),
            constraints=tuple(
                dataclasses.replace(self.constraints[k], terms=remap(self.constraints[k].terms))
                for k in constraint_order
            ),
            objectives=tuple(dataclasses.replace(o, terms=remap(o.terms)) for o in self.objectives),
        )

    def with_rows(self, rows: Sequence[Constraint]) -> LinearProgram:
        """The program with ``rows`` appended in order; the coefficients already gathered
        for this program are reused.

        Raises:
            ProgramError: If a name repeats or a row refers to a variable out of range.
        """
        extended = LinearProgram(self.variables, (*self.constraints, *rows), self.objectives)
        base = self._coefficients()
        added = _row_triplets(rows, len(self.constraints))
        object.__setattr__(
            extended,
            "_triplets",
            tuple(np.concatenate((a, b)) for a, b in zip(base, added, strict=True)),
        )
        object.__setattr__(extended, "_columns", self._column_arrays())
        limits = _row_limits(tuple(rows))
        object.__setattr__(
            extended,
            "_limits",
            tuple(np.concatenate((a, b)) for a, b in zip(self._row_arrays(), limits, strict=True)),
        )
        return extended

    def with_constraint(
        self, name: str, terms: Mapping[str, float], sense: RowSense, rhs: float
    ) -> LinearProgram:
        """The program with one constraint appended, its terms keyed by variable name
        (exact zeros dropped)."""
        indexed = sorted((self.index(k), float(v)) for k, v in terms.items() if v != 0.0)
        return LinearProgram(
            variables=self.variables,
            constraints=(*self.constraints, Constraint(name, sense, float(rhs), tuple(indexed))),
            objectives=self.objectives,
        )

    def with_bounds(self, bounds: Mapping[str, tuple[float, float]]) -> LinearProgram:
        """The program with the bounds of the named variables replaced."""
        variables = list(self.variables)
        for name, (lower, upper) in bounds.items():
            k = self.index(name)
            variables[k] = Variable(name, float(lower), float(upper))
        return LinearProgram(tuple(variables), self.constraints, self.objectives)


class ProgramBuilder:
    """Assembles a ``LinearProgram`` by name, in the order variables, constraints and
    objectives are added.

    Terms are ``(variable name, coefficient)`` pairs; repeated names are summed exactly and
    exact zeros are dropped.
    """

    def __init__(self) -> None:
        self._variables: list[Variable] = []
        self._index: dict[str, int] = {}
        self._constraints: list[Constraint] = []
        self._objectives: list[StageObjective] = []

    def add_variable(self, name: str, lower: float = 0.0, upper: float = math.inf) -> int:
        """Add a variable; returns its index.

        Raises:
            ProgramError: If the name is taken.
        """
        if name in self._index:
            raise ProgramError(f"variable {name!r} already added")
        self._index[name] = len(self._variables)
        self._variables.append(Variable(name, float(lower), float(upper)))
        return self._index[name]

    def _terms(self, terms: Iterable[tuple[str, float]], context: str) -> Terms:
        sums: dict[int, list[float]] = {}
        index = self._index
        for name, value in terms:
            k = index.get(name)
            if k is None:
                raise ProgramError(f"{context}: no variable {name!r}")
            sums.setdefault(k, []).append(float(value))
        merged = ((k, vs[0] if len(vs) == 1 else math.fsum(vs)) for k, vs in sorted(sums.items()))
        return tuple((k, v) for k, v in merged if v != 0.0)

    def add_constraint(
        self, name: str, terms: Iterable[tuple[str, float]], sense: RowSense, rhs: float
    ) -> int:
        """Add a constraint; returns its index."""
        self._constraints.append(Constraint(name, sense, float(rhs), self._terms(terms, name)))
        return len(self._constraints) - 1

    def add_objective(
        self,
        name: str,
        sense: ObjectiveSense,
        terms: Iterable[tuple[str, float]],
        constant: float = 0.0,
    ) -> None:
        """Add the objective of a stage."""
        self._objectives.append(StageObjective(name, sense, self._terms(terms, name), constant))

    def build(self) -> LinearProgram:
        """The program."""
        return LinearProgram(
            tuple(self._variables), tuple(self._constraints), tuple(self._objectives)
        )


# Solutions ------------------------------------------------------------------------------


class SolveStatus(StrEnum):
    """Outcome of a lexicographic solve."""

    OPTIMAL = "optimal"
    """Every stage optimal and the independent check passed."""
    INFEASIBLE = "infeasible"
    """A stage reported infeasible; the program is feasible by construction, so this is a
    modelling or solver error."""
    UNBOUNDED = "unbounded"
    """A stage reported unbounded."""
    SOLVER_FAILURE = "solver_failure"
    """The solver stopped without an optimal status for another reason."""
    CHECK_FAILURE = "check_failure"
    """The solver reported optimal but the independent check of a constraint, a bound or
    a stage value exceeded ``CHECK_TOLERANCE``."""


@dataclass(frozen=True, slots=True)
class PlanSolution:
    """Result of the lexicographic solve of one program.

    Attributes:
        status: Outcome.
        values: Value of every variable by name after the last stage solved; empty when no
            stage produced a solution.
        stage_values: Value of each stage solved, recomputed exactly from ``values`` of
            that stage, by stage name in solve order.
        residuals: Violation of every constraint (by constraint name) and every bound (by
            variable name) at ``values``, recomputed independently of the solver; zero
            where it holds.
        message: Solver diagnostics for a status other than ``OPTIMAL``; empty otherwise.
    """

    status: SolveStatus
    values: Mapping[str, float]
    stage_values: Mapping[str, float]
    residuals: Mapping[str, float]
    message: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.status, SolveStatus):
            raise ProgramError(f"invalid status {self.status!r}")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "stage_values", MappingProxyType(dict(self.stage_values)))
        object.__setattr__(self, "residuals", MappingProxyType(dict(self.residuals)))

    @property
    def accepted(self) -> bool:
        """True when every stage was solved and the independent check passed."""
        return self.status is SolveStatus.OPTIMAL

    @property
    def max_residual(self) -> float:
        """Largest residual; zero when none is recorded."""
        return max(self.residuals.values(), default=0.0)

    def value(self, name: str) -> float:
        """Value of a variable.

        Raises:
            SolverError: If the solution holds no value for it.
        """
        try:
            return self.values[name]
        except KeyError:
            raise SolverError(f"the solution has no value for {name!r}") from None

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "status": self.status.value,
            "stage_values": dict(self.stage_values),
            "max_residual": self.max_residual,
            "message": self.message,
        }


# Day-0 decision -------------------------------------------------------------------------

FAMILY_ROUNDING: Final[Mapping[VariableFamily, RoundingDirection]] = MappingProxyType(
    {
        VariableFamily.PLEDGE: RoundingDirection.UP,
        VariableFamily.SUBSTITUTE_IN: RoundingDirection.UP,
        VariableFamily.CASH_DELIVERED: RoundingDirection.UP,
        VariableFamily.SELL: RoundingDirection.DOWN,
        VariableFamily.UNWIND: RoundingDirection.DOWN,
        VariableFamily.SUBSTITUTE_OUT: RoundingDirection.DOWN,
        VariableFamily.BORROW: RoundingDirection.DOWN,
        VariableFamily.DRAW: RoundingDirection.DOWN,
    }
)
"""Direction in which each day-0 action family is rounded towards feasibility: pledges and
deliveries up (subject to inventory), sales, releases and draws down."""


def _positive_map[K](items: Iterable[tuple[K, float]]) -> Mapping[K, float]:
    return MappingProxyType({k: v for k, v in items if v > 0.0})


@dataclass(frozen=True, slots=True)
class DayZeroDecision:
    """Day-0 decisions read from a solution, before rounding; values not above zero are
    left out.

    Attributes:
        pledges: Quantity pledged by ``(location, line)``, line units; at a location where
            a deficit is called this is the election of securities against it.
        sales: Free quantity sold by line, line units.
        unwinds: Repo-pool quantity unwound by line, line units.
        substitute_in: Quantity delivered to the repo pool by substitution, by line.
        substitute_out: Quantity released from the repo pool by substitution, by line.
        cash_delivered: Cash delivered against the deficit called at a location, USD
            millions: the cash part of the deficit.
        borrow: New incremental borrowing, USD millions.
        draw: New standby draw, USD millions.
        unmet: Planned unmet amount by class, USD millions; never executed.
        unmet_cover: Planned unmet coverage by location, USD millions; never executed.
    """

    pledges: Mapping[tuple[Location, str], float]
    sales: Mapping[str, float]
    unwinds: Mapping[str, float]
    substitute_in: Mapping[str, float]
    substitute_out: Mapping[str, float]
    cash_delivered: Mapping[Location, float]
    borrow: float
    draw: float
    unmet: Mapping[ObligationKind, float]
    unmet_cover: Mapping[Location, float]

    @classmethod
    def from_values(cls, inputs: PlanningInputs, values: Mapping[str, float]) -> DayZeroDecision:
        """Read the day-0 decisions from the values of a solution.

        Raises:
            SolverError: If a day-0 variable has no value.
        """

        def get(name: str) -> float:
            try:
                return float(values[name])
            except KeyError:
                raise SolverError(f"the solution has no value for {name!r}") from None

        return cls(
            pledges=_positive_map(
                ((loc, line), get(pledge_name(line, loc, 0)))
                for line in inputs.securities
                for loc in inputs.locations
            ),
            sales=_positive_map((line, get(sell_name(line, 0))) for line in inputs.securities),
            unwinds=_positive_map((line, get(unwind_name(line, 0))) for line in inputs.treasuries),
            substitute_in=_positive_map(
                (line, get(substitute_in_name(line, 0))) for line in inputs.treasuries
            ),
            substitute_out=_positive_map(
                (line, get(substitute_out_name(line, 0))) for line in inputs.treasuries
            ),
            cash_delivered=_positive_map(
                (loc, get(cash_delivered_name(loc, 0))) for loc in inputs.locations
            ),
            borrow=max(0.0, get(borrow_name(0))),
            draw=max(0.0, get(draw_name(0))),
            unmet=_positive_map((kind, get(unmet_name(kind, 0))) for kind in UNMET_CLASSES),
            unmet_cover=_positive_map(
                (loc, get(unmet_cover_name(loc, 0))) for loc in inputs.locations
            ),
        )

    @property
    def is_empty(self) -> bool:
        """True when no action is decided."""
        return not (
            self.pledges
            or self.sales
            or self.unwinds
            or self.substitute_in
            or self.substitute_out
            or self.cash_delivered
            or self.borrow > 0.0
            or self.draw > 0.0
        )

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form."""
        return {
            "pledges": [[location_token(loc), line, q] for (loc, line), q in self.pledges.items()],
            "sales": dict(self.sales),
            "unwinds": dict(self.unwinds),
            "substitute_in": dict(self.substitute_in),
            "substitute_out": dict(self.substitute_out),
            "cash_delivered": {location_token(k): v for k, v in self.cash_delivered.items()},
            "borrow": self.borrow,
            "draw": self.draw,
            "unmet": {k.value: v for k, v in self.unmet.items()},
            "unmet_cover": {location_token(k): v for k, v in self.unmet_cover.items()},
        }
