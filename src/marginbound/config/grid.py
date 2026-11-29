"""Configuration grid: balance-sheet leverage by liquidity buffer.

Every grid point is built from the reference configuration with NAV and the equity
position unchanged.

Leverage axis. A repo-financed Treasury position is added so that total assets equal the
target leverage times NAV:

- added Treasuries are split across the Treasury lines in the reference proportions;
- the overnight tranche is unchanged and the added repo principal is split equally between
  the term tranches; the lender cap is the opening repo principal plus the reference
  headroom;
- added swaps are copies of each dealer's reference pay-fixed swap, with total notional
  ``added_swap_ratio`` times the added Treasuries, split equally between the dealers;
- the independent amount of each dealer follows the schedule and is posted in the posting
  line: requirement x buffer / valuation percentage of the line, rounded up to the posting
  increment;
- the repo pool holds repo principal / (1 - haircut) plus the reference releasable excess,
  rounded up to the pool increment, filled line by line in the fill order; the remainder is
  unencumbered. Repo principal covers every tranche and any incremental borrowing. The
  releasable excess is the exact reference figure, pool market value less reference
  principal / (1 - haircut) (45 - 40 / 0.95 = 2.894737 in the reference).

At 1.4x (the reference leverage) nothing is added and the opening encumbrance of the
reference is used unchanged: its independent-amount postings and repo pool are kept as they
stand rather than re-derived by the two rules above. The posting rule would give a
different figure where the reference posts more than the rule requires (Dealer B:
2.10 x 1.02 / 0.98 = 2.1857, rounded up to 2.20, against 2.25 posted). The two rules apply
from 2.4x up.

Liquidity buffer axis. Free cash is set to the target with unencumbered holdings of the
buffer line moved the other way, so NAV is unchanged.

A point whose construction needs a negative quantity, or whose opening report is not
feasible, is reported as not constructible with the reason. Quantities are never adjusted
to make a point constructible. Amounts are USD millions at the as-of close.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from marginbound.config.opening import (
    IndependentAmountPosition,
    OpeningReport,
    Status,
    balance_sheet,
    opening_report,
    treasury_valuation_percentage,
)
from marginbound.config.schedule import independent_amount_requirements
from marginbound.config.schema import (
    FundConfig,
    Location,
    OvernightIndexSwap,
    SwapPosition,
    fund_config_json,
)

ROUNDING_DECIMALS = 9
"""Decimals to which a quotient is rounded before a ceiling, removing binary noise."""


class GridError(ValueError):
    """Raised when the reference configuration does not support the construction rules."""


@dataclass(frozen=True, slots=True)
class GridRules:
    """Construction rules of the configuration grid."""

    leverage_levels: tuple[float, ...] = (1.4, 2.4, 4.4, 6.4)
    """Total assets over NAV."""
    cash_levels: tuple[float, ...] = (5.0, 10.0, 20.0)
    """Free cash at the as-of close (USD millions)."""
    added_swap_ratio: float = 0.97
    """Added swap notional per unit of added Treasury market value."""
    overnight_tranche: str = "overnight"
    added_repo_tranches: tuple[str, ...] = ("term_1", "term_2")
    ia_posting_line: str = "T2"
    ia_posting_buffer: float = 1.02
    ia_posting_increment: float = 0.05
    pool_increment: float = 0.01
    pool_fill_order: tuple[str, ...] = ("T10", "T5", "T2")
    buffer_line: str = "T2"
    added_swap_suffix: str = "-ADD"


REFERENCE_GRID_RULES = GridRules()


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GridPoint(_Model):
    """One point of the grid: the built configuration and its opening report, or the reason
    it is not constructible."""

    label: str
    leverage: float
    cash: float
    constructible: bool
    reason: str
    config: FundConfig | None
    report: OpeningReport | None


class GridRow(_Model):
    """Summary of one grid point (USD millions)."""

    label: str
    leverage: float
    cash: float
    constructible: bool
    reason: str
    feasible: bool
    unencumbered_by_line: tuple[tuple[str, float], ...]
    unencumbered_treasuries: float
    independent_amounts: tuple[IndependentAmountPosition, ...]
    repo_principal: float
    repo_pool: float
    uncommitted_cap: float
    swap_notional: float
    """Net pay-fixed swap notional."""
    hedge_ratio: float | None


def point_label(leverage: float, cash: float) -> str:
    """Identifier of a grid point, for example lev24-cash10 for 2.4x and free cash 10."""
    return f"lev{round(leverage * 10)}-cash{round(cash)}"


def ceil_to(value: float, increment: float) -> float:
    """Smallest multiple of the increment at or above the value."""
    if increment <= 0.0:
        raise ValueError("increment must be positive")
    steps = math.ceil(round(value / increment, ROUNDING_DECIMALS))
    decimals = max(0, -math.floor(math.log10(increment))) + 2
    return round(steps * increment, decimals)


def _validate_reference(reference: FundConfig, rules: GridRules) -> None:
    line_ids = {line.line_id for line in reference.treasuries}
    for line_id in (*rules.pool_fill_order, rules.ia_posting_line, rules.buffer_line):
        if line_id not in line_ids:
            raise GridError(f"rule line {line_id} is not a Treasury line of the reference")
    if set(rules.pool_fill_order) != line_ids:
        raise GridError("the pool fill order must list every Treasury line once")
    tranche_ids = [tranche.tranche_id for tranche in reference.repo.tranches]
    for tranche_id in (rules.overnight_tranche, *rules.added_repo_tranches):
        if tranche_id not in tranche_ids:
            raise GridError(f"rule tranche {tranche_id} is not a repo tranche of the reference")
    if not rules.added_repo_tranches:
        raise GridError("at least one tranche must take the added repo principal")
    if reference.cash_independent_amounts:
        raise GridError("the construction rules post the independent amount in securities only")
    for entry in reference.inventory:
        if entry.location is Location.STANDBY_POOL and entry.line_id in line_ids:
            raise GridError("the construction rules do not cover Treasuries in the standby pool")
        if entry.location is Location.CUSTODIAN and entry.line_id != rules.ia_posting_line:
            raise GridError(
                f"the construction rules post the independent amount in {rules.ia_posting_line} "
                "only"
            )
    for agreement in reference.agreements:
        if _swap_template(reference, agreement.dealer_id) is None:
            raise GridError(f"dealer {agreement.dealer_id} has no pay-fixed swap to replicate")


def _swap_template(reference: FundConfig, dealer_id: str) -> OvernightIndexSwap | None:
    for trade in reference.trades:
        if (
            isinstance(trade, OvernightIndexSwap)
            and trade.netting_set == dealer_id
            and trade.position is SwapPosition.PAY_FIXED
        ):
            return trade
    return None


def _pool_principal(config: FundConfig) -> float:
    """Repo principal secured by the pool: every tranche plus incremental borrowing."""
    return config.repo.principal + config.uncommitted.opening_drawn


def _reference_pool_excess(reference: FundConfig) -> float:
    """Reference pool market value less reference principal / (1 - haircut)."""
    pool = sum(
        entry.market_value
        for entry in reference.inventory
        if entry.location is Location.REPO_POOL
        and entry.line_id in {line.line_id for line in reference.treasuries}
    )
    return pool - _pool_principal(reference) / (1.0 - reference.repo.haircut)


def _reference_encumbrance(
    reference: FundConfig,
) -> tuple[dict[str, float], dict[str, float]]:
    """Reference postings by dealer in the posting line, and repo pool by Treasury line."""
    postings = {agreement.dealer_id: 0.0 for agreement in reference.agreements}
    pool = {line.line_id: 0.0 for line in reference.treasuries}
    for entry in reference.inventory:
        if entry.location is Location.CUSTODIAN and entry.dealer_id is not None:
            postings[entry.dealer_id] += entry.market_value
        elif entry.location is Location.REPO_POOL and entry.line_id in pool:
            pool[entry.line_id] += entry.market_value
    return postings, pool


def _rule_encumbrance(
    reference: FundConfig,
    trial: FundConfig,
    holdings: dict[str, float],
    rules: GridRules,
) -> tuple[dict[str, float], dict[str, float]] | str:
    """Postings and repo pool of a point by the posting and pool rules, or the reason the
    rules cannot be applied."""
    posting_line = next(line for line in trial.treasuries if line.line_id == rules.ia_posting_line)
    postings: dict[str, float] = {}
    for requirement in independent_amount_requirements(trial):
        terms = trial.agreement(requirement.dealer_id).independent_amount
        percentage = treasury_valuation_percentage(posting_line, terms, trial.time.as_of)
        if percentage == 0.0:
            return (
                f"{rules.ia_posting_line} is not eligible as independent amount for "
                f"{requirement.dealer_id}"
            )
        postings[requirement.dealer_id] = ceil_to(
            requirement.requirement * rules.ia_posting_buffer / percentage,
            rules.ia_posting_increment,
        )

    pool_target = ceil_to(
        _pool_principal(trial) / (1.0 - trial.repo.haircut) + _reference_pool_excess(reference),
        rules.pool_increment,
    )
    pool: dict[str, float] = {}
    remaining = pool_target
    for line_id in rules.pool_fill_order:
        taken = min(holdings[line_id], remaining)
        pool[line_id] = taken
        remaining -= taken
    if remaining > 0.0:
        return f"Treasuries fall {remaining:.6f} short of the repo pool of {pool_target:.6f}"
    return postings, pool


def _not_constructible(leverage: float, cash: float, reason: str) -> GridPoint:
    return GridPoint(
        label=point_label(leverage, cash),
        leverage=leverage,
        cash=cash,
        constructible=False,
        reason=reason,
        config=None,
        report=None,
    )


def build_point(
    reference: FundConfig,
    leverage: float,
    cash: float,
    rules: GridRules = REFERENCE_GRID_RULES,
) -> GridPoint:
    """Build one grid point from the reference configuration."""
    _validate_reference(reference, rules)
    label = point_label(leverage, cash)
    sheet = balance_sheet(reference)
    added = round(leverage * sheet.nav - sheet.total_assets, ROUNDING_DECIMALS)
    if added < 0.0:
        return _not_constructible(
            leverage,
            cash,
            f"target total assets {leverage * sheet.nav:.6f} are below the reference "
            f"total assets {sheet.total_assets:.6f}",
        )
    data: dict[str, Any] = reference.model_dump(mode="json")
    data["name"] = label

    reference_total = sum(line.opening_market_value for line in reference.treasuries)
    holdings = {
        line.line_id: line.opening_market_value * (1.0 + added / reference_total)
        for line in reference.treasuries
    }

    share = added / len(rules.added_repo_tranches)
    for tranche in data["repo"]["tranches"]:
        if tranche["tranche_id"] in rules.added_repo_tranches:
            tranche["principal"] = tranche["principal"] + share

    dealers = [agreement.dealer_id for agreement in reference.agreements]
    per_dealer = rules.added_swap_ratio * added / len(dealers)
    if per_dealer > 0.0:
        for dealer_id in dealers:
            template = _swap_template(reference, dealer_id)
            if template is None:
                raise GridError(f"dealer {dealer_id} has no pay-fixed swap to replicate")
            data["trades"].append(
                template.model_copy(
                    update={
                        "trade_id": template.trade_id + rules.added_swap_suffix,
                        "notional": per_dealer,
                    }
                ).model_dump(mode="json")
            )

    data["inventory"] = []
    trial = FundConfig.model_validate(data)
    if added == 0.0:
        postings, pool = _reference_encumbrance(reference)
    else:
        built = _rule_encumbrance(reference, trial, holdings, rules)
        if isinstance(built, str):
            return _not_constructible(leverage, cash, built)
        postings, pool = built

    free = {line_id: holdings[line_id] - pool[line_id] for line_id in holdings}
    posted_total = sum(postings.values())
    if free[rules.ia_posting_line] < posted_total:
        return _not_constructible(
            leverage,
            cash,
            f"unencumbered {rules.ia_posting_line} of {free[rules.ia_posting_line]:.6f} after "
            f"the repo pool cannot cover independent-amount postings of {posted_total:.6f}",
        )
    free[rules.ia_posting_line] -= posted_total

    cash_shift = cash - reference.opening_cash
    if free[rules.buffer_line] < cash_shift:
        return _not_constructible(
            leverage,
            cash,
            f"free cash {cash:.2f} needs {cash_shift:.6f} of unencumbered {rules.buffer_line} "
            f"but only {free[rules.buffer_line]:.6f} remains",
        )
    free[rules.buffer_line] -= cash_shift
    holdings[rules.buffer_line] -= cash_shift
    data["opening_cash"] = cash

    for line in data["treasuries"]:
        line["opening_market_value"] = holdings[line["line_id"]]
    inventory: list[dict[str, Any]] = []
    for line in reference.treasuries:
        line_id = line.line_id
        if free[line_id] > 0.0:
            inventory.append(
                {"line_id": line_id, "location": Location.FREE.value, "market_value": free[line_id]}
            )
        if pool[line_id] > 0.0:
            inventory.append(
                {
                    "line_id": line_id,
                    "location": Location.REPO_POOL.value,
                    "market_value": pool[line_id],
                }
            )
        if line_id == rules.ia_posting_line:
            inventory.extend(
                {
                    "line_id": line_id,
                    "location": Location.CUSTODIAN.value,
                    "dealer_id": dealer_id,
                    "market_value": postings[dealer_id],
                }
                for dealer_id in dealers
                if postings[dealer_id] > 0.0
            )
    inventory.extend(
        entry.model_dump(mode="json")
        for entry in reference.inventory
        if entry.line_id == reference.equity.line_id
    )
    data["inventory"] = inventory

    config = FundConfig.model_validate(data)
    report = opening_report(config)
    if not report.feasible:
        failing = [check for check in report.checks if check.status is Status.FAIL]
        reason = "opening report infeasible: " + "; ".join(
            f"{check.name} deficit {check.deficit:.6f}" for check in failing
        )
        return GridPoint(
            label=label,
            leverage=leverage,
            cash=cash,
            constructible=False,
            reason=reason,
            config=config,
            report=report,
        )
    return GridPoint(
        label=label,
        leverage=leverage,
        cash=cash,
        constructible=True,
        reason="",
        config=config,
        report=report,
    )


def build_grid(
    reference: FundConfig, rules: GridRules = REFERENCE_GRID_RULES
) -> tuple[GridPoint, ...]:
    """Every grid point, by leverage then free cash."""
    return tuple(
        build_point(reference, leverage, cash, rules)
        for leverage in rules.leverage_levels
        for cash in rules.cash_levels
    )


def write_grid(points: Sequence[GridPoint], directory: Path) -> tuple[Path, ...]:
    """Write every constructible point to directory/label.json; returns the paths written.

    Points that are not constructible are not written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for point in points:
        if point.constructible and point.config is not None:
            path = directory / f"{point.label}.json"
            path.write_text(fund_config_json(point.config), encoding="utf-8")
            written.append(path)
    return tuple(written)


def grid_rows(points: Sequence[GridPoint]) -> tuple[GridRow, ...]:
    """One summary row per grid point."""
    rows: list[GridRow] = []
    for point in points:
        report = point.report
        if point.config is None or report is None:
            rows.append(
                GridRow(
                    label=point.label,
                    leverage=point.leverage,
                    cash=point.cash,
                    constructible=False,
                    reason=point.reason,
                    feasible=False,
                    unencumbered_by_line=(),
                    unencumbered_treasuries=0.0,
                    independent_amounts=(),
                    repo_principal=0.0,
                    repo_pool=0.0,
                    uncommitted_cap=0.0,
                    swap_notional=0.0,
                    hedge_ratio=None,
                )
            )
            continue
        rows.append(
            GridRow(
                label=point.label,
                leverage=point.leverage,
                cash=point.cash,
                constructible=point.constructible,
                reason=point.reason,
                feasible=report.feasible,
                unencumbered_by_line=report.unencumbered_by_line,
                unencumbered_treasuries=report.unencumbered_treasuries,
                independent_amounts=report.independent_amounts,
                repo_principal=point.config.repo.principal,
                repo_pool=report.repo_pool,
                uncommitted_cap=report.uncommitted_cap,
                swap_notional=report.hedge.swap_notional,
                hedge_ratio=report.hedge.hedge_ratio,
            )
        )
    return tuple(rows)
