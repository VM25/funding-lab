"""Opening feasibility report.

Every test is recomputed from the opening marks and contract terms. The report never
alters its inputs and never rounds a deficit away: a coverage test passes only when the
provided amount is at least the requirement in exact floating-point comparison. Equality
tests (inventory conservation) use a relative reconciliation tolerance of 1e-9.

Amounts are USD millions at the as-of close. Interest-rate sensitivities are USD millions
per basis point.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from marginbound.config.schedule import independent_amount_requirements
from marginbound.config.schema import (
    BASIS_POINT,
    BusinessDayConvention,
    EquityForward,
    FundConfig,
    IndependentAmountTerms,
    Location,
    OvernightIndexSwap,
    ScheduledDate,
    SwapPosition,
    TreasuryLine,
)
from marginbound.config.timegrid import (
    TimeGrid,
    adjust,
    grid_from_settings,
    is_business_day,
    nth_business_day_of_month,
)

RECONCILIATION_REL_TOL = 1e-9


class Status(StrEnum):
    """Outcome of one test."""

    PASS = "pass"
    FAIL = "fail"


class Comparison(StrEnum):
    """How provided is compared with requirement."""

    AT_LEAST = "at_least"
    GREATER_THAN = "greater_than"
    AT_MOST = "at_most"
    EQUAL = "equal"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CheckResult(_Model):
    """One feasibility test.

    surplus is the signed headroom: provided - requirement for at_least, greater_than and
    equal tests, requirement - provided for at_most tests. A negative surplus is a deficit.
    """

    name: str
    comparison: Comparison
    requirement: float
    provided: float
    surplus: float
    status: Status
    note: str = ""

    @property
    def deficit(self) -> float:
        """Shortfall, zero when the surplus is non-negative."""
        return 0.0 if self.surplus >= 0.0 else -self.surplus


class DateCheck(_Model):
    """Calendar check of one contractual date."""

    item: str
    date: dt.date
    stated_day: int | None
    grid_day: int | None
    expected_date: dt.date | None
    business_day: bool
    status: Status
    note: str = ""


class BalanceSheet(_Model):
    """Opening balance sheet at market value. Derivatives are zero-valued at inception.

    Liabilities are repo principal, interest already accrued on repo at the as-of close,
    and incremental and standby borrowing drawn.
    """

    cash: float
    """Free cash."""
    cash_independent_amount: float
    """Cash posted as independent amount at the custodians."""
    treasuries: float
    equity: float
    derivatives: float
    total_assets: float
    repo: float
    """Repo principal, all tranches."""
    repo_accrued_interest: float
    """Interest accrued on repo at the as-of close and not yet paid, all tranches."""
    uncommitted: float
    standby: float
    total_liabilities: float
    nav: float
    leverage: float | None
    """Total assets divided by NAV; None when NAV is not positive."""


class InventoryRow(_Model):
    """Market value of one line by location."""

    line_id: str
    holding: float
    free: float
    repo_pool: float
    standby_pool: float
    custodian: tuple[tuple[str, float], ...]
    """(dealer_id, market value) for every dealer."""


class IndependentAmountPosition(_Model):
    """Independent amount required and posted for one dealer."""

    dealer_id: str
    requirement: float
    posted_securities: float
    """Market value of securities at the custodian."""
    posted_cash: float
    valued: float
    """Posted collateral at the valuation percentages."""


class HedgeSummary(_Model):
    """First-order interest-rate hedge of the Treasury holdings by the swaps.

    Treasury sensitivity is the loss per basis point rise in yields, market value times
    modified duration times 1e-4. Swap sensitivity is the gain per basis point rise in par
    rates: notional times the per-unit sensitivity, positive for pay-fixed and negative for
    receive-fixed. The hedge ratio is swap over Treasury sensitivity.
    """

    treasury_sensitivity_per_bp: float
    swap_sensitivity_per_bp: float
    swap_notional: float
    """Net pay-fixed swap notional."""
    hedge_ratio: float | None
    """None when the Treasury sensitivity is zero."""


class OpeningReport(_Model):
    """Opening feasibility of a configuration."""

    config_name: str
    as_of: dt.date
    balance_sheet: BalanceSheet
    unencumbered_treasuries: float
    unencumbered_by_line: tuple[tuple[str, float], ...]
    """(line_id, free market value) for every Treasury line."""
    inventory: tuple[InventoryRow, ...]
    independent_amounts: tuple[IndependentAmountPosition, ...]
    repo_pool: float
    """Market value of eligible collateral in the repo pool."""
    uncommitted_cap: float
    hedge: HedgeSummary
    checks: tuple[CheckResult, ...]
    date_checks: tuple[DateCheck, ...]
    feasible: bool

    def check(self, name: str) -> CheckResult:
        """Check by name."""
        for result in self.checks:
            if result.name == name:
                return result
        raise KeyError(name)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=RECONCILIATION_REL_TOL, abs_tol=0.0)


def _check(
    name: str, comparison: Comparison, requirement: float, provided: float, note: str = ""
) -> CheckResult:
    match comparison:
        case Comparison.AT_LEAST:
            surplus = provided - requirement
            passed = provided >= requirement
        case Comparison.GREATER_THAN:
            surplus = provided - requirement
            passed = provided > requirement
        case Comparison.AT_MOST:
            surplus = requirement - provided
            passed = provided <= requirement
        case Comparison.EQUAL:
            surplus = provided - requirement
            passed = _close(provided, requirement)
    return CheckResult(
        name=name,
        comparison=comparison,
        requirement=requirement,
        provided=provided,
        surplus=surplus,
        status=Status.PASS if passed else Status.FAIL,
        note=note,
    )


def _add_years(day: dt.date, years: int) -> dt.date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def treasury_valuation_percentage(
    line: TreasuryLine, terms: IndependentAmountTerms, as_of: dt.date
) -> float:
    """Independent-amount valuation percentage by residual maturity at the as-of date.

    Residual maturity is compared with whole-year anniversaries of the as-of date, so a
    note maturing after the fifth anniversary is in the bucket starting at five years.
    Returns 0 when the residual maturity is outside every bucket (ineligible).
    """
    for bucket in terms.treasury_valuation:
        lower = _add_years(as_of, bucket.lower_years)
        upper = _add_years(as_of, bucket.upper_years)
        below_upper = line.maturity <= upper if bucket.upper_inclusive else line.maturity < upper
        if lower <= line.maturity and below_upper:
            return bucket.percentage
    return 0.0


def _market_value(
    config: FundConfig, location: Location, dealer_id: str | None = None
) -> dict[str, float]:
    values: dict[str, float] = {}
    for entry in config.inventory:
        if entry.location is location and entry.dealer_id == dealer_id:
            values[entry.line_id] = values.get(entry.line_id, 0.0) + entry.market_value
    return values


def balance_sheet(config: FundConfig) -> BalanceSheet:
    """Opening balance sheet from opening market values and outstanding borrowing.

    Opening accrued interest on repo is a liability, so NAV is total assets less principal,
    accrued interest and drawn borrowing.
    """
    treasuries = sum(line.opening_market_value for line in config.treasuries)
    equity = config.equity.opening_market_value
    derivatives = 0.0
    cash_ia = sum(posting.amount for posting in config.cash_independent_amounts)
    total_assets = config.opening_cash + cash_ia + treasuries + equity + derivatives
    repo = config.repo.principal
    accrued = sum(tranche.opening_accrued_interest for tranche in config.repo.tranches)
    uncommitted = config.uncommitted.opening_drawn
    standby = config.standby.opening_drawn
    total_liabilities = repo + accrued + uncommitted + standby
    nav = total_assets - total_liabilities
    return BalanceSheet(
        cash=config.opening_cash,
        cash_independent_amount=cash_ia,
        treasuries=treasuries,
        equity=equity,
        derivatives=derivatives,
        total_assets=total_assets,
        repo=repo,
        repo_accrued_interest=accrued,
        uncommitted=uncommitted,
        standby=standby,
        total_liabilities=total_liabilities,
        nav=nav,
        leverage=total_assets / nav if nav > 0 else None,
    )


def _holdings(config: FundConfig) -> dict[str, float]:
    holdings = {line.line_id: line.opening_market_value for line in config.treasuries}
    holdings[config.equity.line_id] = config.equity.opening_market_value
    return holdings


def inventory_table(config: FundConfig) -> tuple[InventoryRow, ...]:
    """Market value of every line by location."""
    dealers = [agreement.dealer_id for agreement in config.agreements]
    free = _market_value(config, Location.FREE)
    repo = _market_value(config, Location.REPO_POOL)
    standby = _market_value(config, Location.STANDBY_POOL)
    custodian = {dealer: _market_value(config, Location.CUSTODIAN, dealer) for dealer in dealers}
    return tuple(
        InventoryRow(
            line_id=line_id,
            holding=holding,
            free=free.get(line_id, 0.0),
            repo_pool=repo.get(line_id, 0.0),
            standby_pool=standby.get(line_id, 0.0),
            custodian=tuple((dealer, custodian[dealer].get(line_id, 0.0)) for dealer in dealers),
        )
        for line_id, holding in _holdings(config).items()
    )


def _conservation_checks(rows: Iterable[InventoryRow]) -> list[CheckResult]:
    results = []
    for row in rows:
        allocated = (
            row.free + row.repo_pool + row.standby_pool + sum(value for _, value in row.custodian)
        )
        if _close(allocated, row.holding):
            note = ""
        elif allocated > row.holding:
            note = "locations exceed the holding: quantity pledged more than once"
        else:
            note = "locations fall short of the holding: quantity unallocated"
        results.append(
            _check(f"inventory.{row.line_id}", Comparison.EQUAL, row.holding, allocated, note)
        )
    return results


def _eligibility_check(config: FundConfig) -> CheckResult:
    treasuries = {line.line_id: line for line in config.treasuries}
    ineligible = 0.0
    items: list[str] = []
    for entry in config.inventory:
        if entry.location is Location.FREE or entry.market_value == 0.0:
            continue
        line = treasuries.get(entry.line_id)
        if entry.location is Location.REPO_POOL:
            eligible = line is not None
        elif entry.location is Location.CUSTODIAN and entry.dealer_id is not None:
            terms = config.agreement(entry.dealer_id).independent_amount
            eligible = (
                line is not None
                and treasury_valuation_percentage(line, terms, config.time.as_of) > 0.0
            )
        else:
            eligible = True
        if not eligible:
            ineligible += entry.market_value
            where = entry.location.value + (f":{entry.dealer_id}" if entry.dealer_id else "")
            items.append(f"{entry.line_id}@{where}")
    note = "ineligible: " + ", ".join(items) if items else ""
    return _check("collateral.eligibility", Comparison.AT_MOST, 0.0, ineligible, note)


def _repo_checks(config: FundConfig) -> list[CheckResult]:
    treasury_ids = {line.line_id for line in config.treasuries}
    pool = _market_value(config, Location.REPO_POOL)
    eligible_value = sum(value for line_id, value in pool.items() if line_id in treasury_ids)
    haircut = config.repo.haircut
    secured = config.repo_secured_amount
    return [
        _check("repo.coverage", Comparison.AT_LEAST, secured, eligible_value * (1.0 - haircut)),
        _check(
            "repo.releasable_excess",
            Comparison.AT_LEAST,
            secured / (1.0 - haircut),
            eligible_value,
            "surplus is the excess releasable at market value",
        ),
    ]


def independent_amount_positions(config: FundConfig) -> tuple[IndependentAmountPosition, ...]:
    """Requirement, posted collateral and its value at the valuation percentages, per dealer."""
    treasuries = {line.line_id: line for line in config.treasuries}
    results = []
    for requirement in independent_amount_requirements(config):
        terms = config.agreement(requirement.dealer_id).independent_amount
        posted = _market_value(config, Location.CUSTODIAN, requirement.dealer_id)
        cash = config.cash_independent_amount(requirement.dealer_id)
        valued = cash * terms.cash_valuation + sum(
            value * treasury_valuation_percentage(treasuries[line_id], terms, config.time.as_of)
            for line_id, value in posted.items()
            if line_id in treasuries
        )
        results.append(
            IndependentAmountPosition(
                dealer_id=requirement.dealer_id,
                requirement=requirement.requirement,
                posted_securities=sum(posted.values()),
                posted_cash=cash,
                valued=valued,
            )
        )
    return tuple(results)


def _independent_amount_checks(
    positions: Iterable[IndependentAmountPosition],
) -> list[CheckResult]:
    return [
        _check(
            f"independent_amount.{position.dealer_id}",
            Comparison.AT_LEAST,
            position.requirement,
            position.valued,
        )
        for position in positions
    ]


def first_order_hedge(config: FundConfig) -> HedgeSummary:
    """First-order hedge ratio of the Treasury holdings by the swaps (information only)."""
    treasury = sum(
        line.opening_market_value * line.first_order_modified_duration * BASIS_POINT
        for line in config.treasuries
    )
    swap = 0.0
    notional = 0.0
    for trade in config.trades:
        if isinstance(trade, OvernightIndexSwap):
            sign = 1.0 if trade.position is SwapPosition.PAY_FIXED else -1.0
            swap += sign * trade.notional * trade.first_order_sensitivity_per_bp
            notional += sign * trade.notional
    return HedgeSummary(
        treasury_sensitivity_per_bp=treasury,
        swap_sensitivity_per_bp=swap,
        swap_notional=notional,
        hedge_ratio=swap / treasury if treasury > 0.0 else None,
    )


def _standby_checks(config: FundConfig, nav: float) -> list[CheckResult]:
    terms = config.standby
    treasury_ids = {line.line_id for line in config.treasuries}
    pool = _market_value(config, Location.STANDBY_POOL)
    treasury_value = sum(v for k, v in pool.items() if k in treasury_ids) * (
        1.0 - terms.treasury_haircut
    )
    equity_value = pool.get(config.equity.line_id, 0.0) * (1.0 - terms.equity_haircut)
    equity_cap = terms.equity_max_share_of_drawn * terms.opening_drawn
    counted = treasury_value + min(equity_value, equity_cap)
    return [
        _check("standby.drawn_within_limit", Comparison.AT_LEAST, terms.opening_drawn, terms.limit),
        _check("standby.coverage", Comparison.AT_LEAST, terms.opening_drawn, counted),
        _check(
            "standby.nav_condition",
            Comparison.AT_LEAST,
            terms.min_nav_fraction * nav,
            nav,
            "NAV at the opening close against the availability threshold",
        ),
    ]


def _scheduled(
    item: str, scheduled: ScheduledDate, grid: TimeGrid, expected: dt.date | None = None
) -> DateCheck:
    business = is_business_day(scheduled.date, grid.holidays)
    grid_day = grid.day_of(scheduled.date) if grid.contains(scheduled.date) else None
    problems = []
    if not business:
        problems.append("not a business day")
    if grid_day is None:
        if business:
            problems.append("not on the grid")
    elif grid_day != scheduled.day:
        problems.append(f"stated day {scheduled.day} but grid day {grid_day}")
    if expected is not None and expected != scheduled.date:
        problems.append(f"contract rule gives {expected.isoformat()}")
    return DateCheck(
        item=item,
        date=scheduled.date,
        stated_day=scheduled.day,
        grid_day=grid_day,
        expected_date=expected,
        business_day=business,
        status=Status.FAIL if problems else Status.PASS,
        note="; ".join(problems),
    )


def _plain(item: str, date: dt.date, grid: TimeGrid, note: str = "") -> DateCheck:
    business = is_business_day(date, grid.holidays)
    return DateCheck(
        item=item,
        date=date,
        stated_day=None,
        grid_day=grid.day_of(date) if grid.contains(date) else None,
        expected_date=None,
        business_day=business,
        status=Status.PASS if business else Status.FAIL,
        note=note if business else "; ".join(filter(None, ["not a business day", note])),
    )


def _coupon_payment_dates(
    line: TreasuryLine, grid: TimeGrid, horizon_end: dt.date
) -> dict[dt.date, dt.date]:
    """Coupon payment dates on days 1 to the horizon, each mapped to its unadjusted date.

    A coupon whose unadjusted date is not a business day is paid on the following business
    day with no additional interest.
    """
    start = grid.date_of(1)
    payments: dict[dt.date, dt.date] = {}
    for year in range(start.year - 1, horizon_end.year + 1):
        for month, day in line.coupon_month_pairs:
            unadjusted = dt.date(year, month, day)
            if unadjusted > line.maturity:
                continue
            payment = adjust(unadjusted, BusinessDayConvention.FOLLOWING, grid.holidays)
            if start <= payment <= horizon_end:
                payments[payment] = unadjusted
    return dict(sorted(payments.items()))


def _coupon_checks(line: TreasuryLine, grid: TimeGrid, horizon_end: dt.date) -> list[DateCheck]:
    expected = _coupon_payment_dates(line, grid, horizon_end)
    listed = {payment.date: payment for payment in line.coupon_payments}
    results = []
    for date, unadjusted in expected.items():
        moved = f"unadjusted {unadjusted.isoformat()}, following" if unadjusted != date else ""
        payment = listed.get(date)
        if payment is None:
            results.append(
                DateCheck(
                    item=f"{line.line_id} coupon",
                    date=date,
                    stated_day=None,
                    grid_day=grid.day_of(date) if grid.contains(date) else None,
                    expected_date=date,
                    business_day=is_business_day(date, grid.holidays),
                    status=Status.FAIL,
                    note="; ".join(
                        filter(None, ["coupon payment on the horizon not listed", moved])
                    ),
                )
            )
        else:
            check = _scheduled(f"{line.line_id} coupon", payment, grid, date)
            if moved:
                check = check.model_copy(
                    update={"note": "; ".join(filter(None, [check.note, moved]))}
                )
            results.append(check)
    for date, payment in sorted(listed.items()):
        if date not in expected:
            check = _scheduled(f"{line.line_id} coupon", payment, grid)
            results.append(
                check.model_copy(
                    update={
                        "status": Status.FAIL,
                        "note": "; ".join(
                            filter(None, [check.note, "not a coupon payment date on the horizon"])
                        ),
                    }
                )
            )
    return results


def date_checks(config: FundConfig, grid: TimeGrid) -> tuple[DateCheck, ...]:
    """Calendar checks of maturities and payment dates."""
    horizon_end = grid.date_of(config.time.horizon_days)
    results: list[DateCheck] = []
    for line in config.treasuries:
        paid = adjust(line.maturity, BusinessDayConvention.FOLLOWING, grid.holidays)
        moved = (
            f"unadjusted {line.maturity.isoformat()}, following" if paid != line.maturity else ""
        )
        results.append(_plain(f"{line.line_id} maturity", paid, grid, moved))
        results.extend(_coupon_checks(line, grid, horizon_end))
    for tranche in config.repo.tranches:
        if tranche.maturity is not None:
            results.append(
                _scheduled(f"repo {tranche.tranche_id} maturity", tranche.maturity, grid)
            )
    for trade in config.trades:
        match trade:
            case EquityForward():
                results.append(_plain(f"{trade.trade_id} settlement", trade.settlement_date, grid))
            case OvernightIndexSwap():
                results.append(_scheduled(f"{trade.trade_id} effective", trade.effective, grid))
                adjusted = adjust(trade.maturity, trade.period_end_convention, grid.holidays)
                note = (
                    f"unadjusted {trade.maturity.isoformat()}, {trade.period_end_convention.value}"
                    if adjusted != trade.maturity
                    else ""
                )
                results.append(_plain(f"{trade.trade_id} maturity", adjusted, grid, note))
    for agreement in config.agreements:
        vm = agreement.variation_margin
        payment = vm.interest_payment
        expected = nth_business_day_of_month(
            payment.date.year, payment.date.month, vm.interest_payment_business_day, grid.holidays
        )
        results.append(
            _scheduled(f"{agreement.dealer_id} collateral interest", payment, grid, expected)
        )
    fee = config.standby.fee_payment
    expected_fee = nth_business_day_of_month(
        fee.date.year, fee.date.month, config.standby.fee_payment_business_day, grid.holidays
    )
    results.append(_scheduled("standby commitment fee", fee, grid, expected_fee))
    results.append(_plain("standby commitment end", config.standby.commitment_end, grid))
    return tuple(results)


def opening_report(config: FundConfig) -> OpeningReport:
    """Recompute every opening test from marks and terms."""
    grid = grid_from_settings(config.time)
    sheet = balance_sheet(config)
    rows = inventory_table(config)
    dates = date_checks(config, grid)
    failed_dates = [check for check in dates if check.status is Status.FAIL]
    checks: list[CheckResult] = [
        _check(
            "balance_sheet.nav",
            Comparison.GREATER_THAN,
            config.failure.insolvency_nav_threshold,
            sheet.nav,
        )
    ]
    checks.extend(_conservation_checks(rows))
    checks.append(_eligibility_check(config))
    checks.extend(_repo_checks(config))
    positions = independent_amount_positions(config)
    checks.extend(_independent_amount_checks(positions))
    checks.append(
        _check(
            "lender.exposure",
            Comparison.AT_MOST,
            config.uncommitted_cap,
            config.repo.principal + config.uncommitted.opening_drawn,
            "repo principal plus incremental borrowing against the lender cap",
        )
    )
    checks.extend(_standby_checks(config, sheet.nav))
    checks.append(
        _check(
            "calendar",
            Comparison.AT_LEAST,
            float(len(dates)),
            float(len(dates) - len(failed_dates)),
            "; ".join(f"{check.item}: {check.note}" for check in failed_dates),
        )
    )
    treasury_ids = {line.line_id for line in config.treasuries}
    by_line = tuple((row.line_id, row.free) for row in rows if row.line_id in treasury_ids)
    pool = _market_value(config, Location.REPO_POOL)
    return OpeningReport(
        config_name=config.name,
        as_of=config.time.as_of,
        balance_sheet=sheet,
        unencumbered_treasuries=sum(value for _, value in by_line),
        unencumbered_by_line=by_line,
        inventory=rows,
        independent_amounts=positions,
        repo_pool=sum(value for line_id, value in pool.items() if line_id in treasury_ids),
        uncommitted_cap=config.uncommitted_cap,
        hedge=first_order_hedge(config),
        checks=tuple(checks),
        date_checks=dates,
        feasible=all(check.status is Status.PASS for check in checks),
    )
