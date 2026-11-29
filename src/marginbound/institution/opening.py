"""Opening of the institution at the as-of close.

The instruments are built at the as-of market state. The opening balances are posted
against opening equity: free cash; each security line at its dirty market value (valued
quantity times the as-of dirty value per unit); cash posted as independent amount; repo
principal by tranche with any opening accrued interest; incremental and standby borrowing
drawn. Derivatives open at zero value and post nothing. The inventory receives, at each
configured location, the quantity ``market value / dirty value per unit`` at the as-of
close: face in USD millions for a note, index units for the equity line.

The configuration's opening feasibility report and the instruments' inception checks are
run first. The report counts opening accrued interest on repo as a liability, as the
ledger does, so its NAV and leverage are the ledger's. Nothing is ever adjusted to pass
them: a failing opening raises OpeningInfeasibleError carrying both reports. The first
reconciliation then runs on the opened state.
"""

from __future__ import annotations

from dataclasses import dataclass

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.opening import OpeningReport, Status, opening_report
from marginbound.config.schema import FundConfig
from marginbound.config.schema import Location as ConfigLocation
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.inventory import (
    FREE,
    REPO_POOL,
    STANDBY_POOL,
    Inventory,
    Location,
    custodian,
)
from marginbound.institution.ledger import Entry, Ledger
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import opening_balance
from marginbound.institution.reconciliation import ReconciliationReport, reconcile
from marginbound.institution.revaluation import unit_accrued_interest
from marginbound.institution.state import InstitutionError, InstitutionState, LineMark
from marginbound.instruments.context import InstrumentError, OvernightFixings, ValuationContext
from marginbound.instruments.portfolio import InceptionReport, Portfolio, build_portfolio
from marginbound.market.calendar import BusinessCalendar, simulation_grid
from marginbound.market.spread import sofr_spread_from_parameters
from marginbound.market.state import MarketState

OPENING_DAY = 0
OPENING_POSITION = EventPosition.OPEN
OPENING_REASON = "opening encumbrance"


class OpeningInfeasibleError(InstitutionError):
    """Raised when the configuration cannot be opened as stated.

    Attributes:
        feasibility: Opening feasibility report of the configuration.
        inception: Inception checks of the instruments at the as-of close.
        failures: Names of the failing feasibility checks and inception items.
    """

    def __init__(
        self,
        feasibility: OpeningReport,
        inception: InceptionReport,
        failures: tuple[str, ...],
    ) -> None:
        super().__init__(f"opening of {feasibility.config_name!r} is infeasible: {failures}")
        self.feasibility = feasibility
        self.inception = inception
        self.failures = failures


@dataclass(frozen=True, slots=True)
class InstitutionOpeningReport:
    """Reports of a successful opening.

    Attributes:
        feasibility: Opening feasibility report of the configuration.
        inception: Inception checks of the instruments at the as-of close.
        reconciliation: First reconciliation of the opened state.
        quantities: Opening quantity by (line, location), line units.
    """

    feasibility: OpeningReport
    inception: InceptionReport
    reconciliation: ReconciliationReport
    quantities: tuple[tuple[str, Location, float], ...]


@dataclass(frozen=True, slots=True)
class OpenedInstitution:
    """The opened state and its opening report."""

    state: InstitutionState
    report: InstitutionOpeningReport


def _location(location: ConfigLocation, dealer_id: str | None) -> Location:
    match location:
        case ConfigLocation.FREE:
            return FREE
        case ConfigLocation.REPO_POOL:
            return REPO_POOL
        case ConfigLocation.STANDBY_POOL:
            return STANDBY_POOL
        case ConfigLocation.CUSTODIAN:
            if dealer_id is None:
                raise InstitutionError("a custodian holding names its dealer")
            return custodian(dealer_id)


def _failures(
    feasibility: OpeningReport, inception: InceptionReport, require_duration_buckets: bool
) -> tuple[str, ...]:
    failed = [check.name for check in feasibility.checks if check.status is not Status.PASS]
    failed.extend(
        f"inception.{check.item}"
        for check in (*inception.derivative_values, *inception.line_values)
        if not check.passed
    )
    if require_duration_buckets:
        failed.extend(
            f"inception.duration_bucket.{check.trade_id}"
            for check in inception.duration_buckets
            if not check.passed
        )
    return tuple(failed)


def _fill_inventory(
    configuration: FundConfig, portfolio: Portfolio, context: ValuationContext
) -> tuple[Inventory, tuple[tuple[str, Location, float], ...]]:
    inventory = Inventory()
    quantities: list[tuple[str, Location, float]] = []
    for holding in configuration.inventory:
        if holding.market_value == 0.0:
            continue
        location = _location(holding.location, holding.dealer_id)
        quantity = holding.market_value / portfolio.unit_value(holding.line_id, context)
        inventory.receive(
            OPENING_DAY, OPENING_POSITION, holding.line_id, quantity, location, OPENING_REASON
        )
        quantities.append((holding.line_id, location, quantity))
    return inventory, tuple(quantities)


def _opening_entries(
    configuration: FundConfig, portfolio: Portfolio, inventory: Inventory, context: ValuationContext
) -> list[Entry]:
    entries: list[Entry] = list(opening_balance(FREE_CASH, configuration.opening_cash))
    for line_id in portfolio.line_ids:
        value = inventory.valued(line_id) * portfolio.unit_value(line_id, context)
        entries.extend(opening_balance(Account(AccountType.SECURITIES, line_id), value))
    for posting in configuration.cash_independent_amounts:
        account = Account(AccountType.CASH_INDEPENDENT_AMOUNT, posting.dealer_id)
        entries.extend(opening_balance(account, posting.amount))
    for tranche in configuration.repo.tranches:
        principal = Account(AccountType.REPO_PRINCIPAL, tranche.tranche_id)
        entries.extend(opening_balance(principal, tranche.principal))
        accrued = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, tranche.tranche_id)
        entries.extend(opening_balance(accrued, tranche.opening_accrued_interest))
    entries.extend(
        opening_balance(
            Account(AccountType.INCREMENTAL_BORROWING), configuration.uncommitted.opening_drawn
        )
    )
    entries.extend(
        opening_balance(Account(AccountType.STANDBY_DRAWN), configuration.standby.opening_drawn)
    )
    return entries


def open_institution(
    configuration: FundConfig,
    parameters: ParameterFile,
    *,
    require_duration_buckets: bool = True,
) -> OpenedInstitution:
    """Open the fund at the as-of close of the parameter file.

    Args:
        configuration: Fund configuration.
        parameters: Parameter file giving the as-of Treasury curve, overnight rate and
            synthetic SOFR spread.
        require_duration_buckets: When True, a swap whose annuity-style fixed-leg
            modified duration (fixed coupons alone) on the as-of SOFR curve falls outside
            its configured independent-amount bucket makes the opening infeasible. A
            setting that fixes the independent-amount requirements regardless of the curve
            may pass False; the check is still computed and reported.

    Raises:
        OpeningInfeasibleError: If a feasibility check or an inception check fails.
        InstitutionError: If the instruments cannot be built or valued at the as-of close.
        ReconciliationBreachError: If the first reconciliation fails.
    """
    calendar = BusinessCalendar.from_time_settings(configuration.time)
    grid = simulation_grid(configuration.time)
    spread = sofr_spread_from_parameters(parameters)
    as_of_state = MarketState.from_parameters(parameters, configuration.equity.index_level)
    fixings = OvernightFixings({as_of_state.date: as_of_state.overnight_rate})
    context = ValuationContext(as_of_state, spread, calendar, fixings)
    try:
        portfolio = build_portfolio(configuration, as_of_state, spread, calendar)
        inception = portfolio.inception_report(context)
    except InstrumentError as error:
        message = f"instruments cannot be built at the as-of close: {error}"
        raise InstitutionError(message) from error
    feasibility = opening_report(configuration)
    failures = _failures(feasibility, inception, require_duration_buckets)
    if failures:
        raise OpeningInfeasibleError(feasibility, inception, failures)

    inventory, quantities = _fill_inventory(configuration, portfolio, context)
    ledger = Ledger()
    ledger.post_all(_opening_entries(configuration, portfolio, inventory, context))
    marks = {
        line_id: LineMark(
            line_id,
            portfolio.unit_value(line_id, context),
            unit_accrued_interest(portfolio, line_id, context),
        )
        for line_id in portfolio.line_ids
    }
    state = InstitutionState(
        configuration=configuration,
        portfolio=portfolio,
        calendar=calendar,
        grid=grid,
        spread=spread,
        ledger=ledger,
        inventory=inventory,
        _market_state=as_of_state,
        _fixings=fixings,
        _line_marks=marks,
        _netting_set_values=dict.fromkeys(portfolio.netting_sets, 0.0),
    )
    first = reconcile(state, as_of_state)
    report = InstitutionOpeningReport(feasibility, inception, first, quantities)
    return OpenedInstitution(state, report)
