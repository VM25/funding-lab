"""Collateral mathematics of the secured contracts: the repo pool, the standby pool and the
independent amount.

Units and signs. Amounts are USD millions; quantities are line units; haircuts and rates are
decimals. The collateral value of a quantity ``q`` of a line with dirty value ``u`` per unit
at the mark and haircut ``h`` is ``q u (1 - h)``. A line absent from a haircut mapping is
ineligible at that location and counts zero. Cash collateral counts at its valuation
percentage (100% in every shipped setting).

Marks. Every coverage valuation of business day ``t``, the test at 10:00, the elections and
validations at the decision and the deliveries judged in the securities window, uses the
dirty marks of the close of ``t - 1``. A coupon paid at 6a lowers the state's mark by the
coupon (``LineMark.after_coupon``); ``close_unit_value`` adds it back, so a delivery on a
coupon date is judged at the same value as the election it meets. The fall in dirty price
enters the next day's test. A pooled quantity whose sale has executed carries no value.

Coverage. With ``T`` the Treasuries after haircut, ``E`` the equity after haircut, ``K`` the
cash collateral and ``R`` the amount secured:

* repo pool: ``T + K >= R``, ``R`` the principal and accrued interest of every tranche and
  of incremental borrowing, pro forma for the payments due in the day's securities window
  and for unwinds settling that day;
* standby pool: ``T + min(E, s D) + K >= R``, ``D`` the amount drawn, ``s`` the equity
  share limit (one half) and ``R`` the drawn amount plus accrued interest;
* independent amount: securities at the valuation percentages plus cash at 100% against
  the requirement.

The deficit ``max(R - collateral, 0)`` is called when it is at least the call threshold;
the excess ``max(collateral - R, 0)`` is releasable on request.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from marginbound.config.opening import treasury_valuation_percentage
from marginbound.config.schema import FundConfig
from marginbound.funding.actions import (
    INCREMENTAL,
    STANDBY_INTEREST_CONTRACT,
    SecurityQuantity,
)
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import (
    FREE,
    REPO_POOL,
    STANDBY_POOL,
    Location,
    LocationKind,
    SaleStage,
)
from marginbound.institution.positions import EventPosition
from marginbound.institution.state import LineMark
from marginbound.market.daycount import act_360
from marginbound.simulation.components import StepContext
from marginbound.simulation.errors import ComputationalError
from marginbound.simulation.obligations import (
    Obligation,
    ObligationForm,
    ObligationKind,
    SettlementLeg,
)
from marginbound.simulation.policy import Notice, TermValue

CALL_TOLERANCE: Final = 1e-12
"""Representation guard on the comparison of a deficit with its call threshold, USD
millions."""

DEFICIT_TOP_UPS: Final[Mapping[ObligationKind, ObligationKind]] = MappingProxyType(
    {
        ObligationKind.REPO_DEFICIT_CASH: ObligationKind.REPO_POOL_TOP_UP,
        ObligationKind.STANDBY_DEFICIT_CASH: ObligationKind.STANDBY_POOL_TOP_UP,
        ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH: ObligationKind.INDEPENDENT_AMOUNT_DELIVERY,
    }
)
"""Securities class that takes the elected part of each coverage-deficit cash class."""


class CollateralError(ComputationalError):
    """Raised for invalid collateral inputs; inside a path it ends the path with a
    computational status."""


def _finite(value: float, name: str, *, minimum: float | None = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise CollateralError(f"{name} must be a finite number, got {value!r}")
    if minimum is not None and value < minimum:
        raise CollateralError(f"{name} must be at least {minimum}, got {value}")
    return float(value)


def _haircut(value: float, name: str) -> float:
    haircut = _finite(value, name)
    if not haircut < 1.0:
        raise CollateralError(f"{name} must be below 1, got {haircut}")
    return haircut


# Values ---------------------------------------------------------------------------------


def close_unit_value(mark: LineMark) -> float:
    """Dirty value of one unit at the close of the mark, USD millions: the state's mark
    plus any coupon paid on the line since that close."""
    return mark.dirty_per_unit + mark.coupons_per_unit


def collateral_value(quantity: float, unit_value: float, haircut: float) -> float:
    """``q u (1 - h)``, USD millions.

    Raises:
        CollateralError: If an input is not finite, the quantity or value is negative, or
            the haircut is outside [0, 1).
    """
    q = _finite(quantity, "quantity")
    u = _finite(unit_value, "unit value")
    return q * u * (1.0 - _haircut(haircut, "haircut"))


@dataclass(frozen=True, slots=True)
class CollateralLine:
    """A quantity of one line at a location, with its mark and haircut.

    Attributes:
        line: Security line.
        quantity: Quantity, line units, non-negative.
        unit_value: Dirty value of one unit at the mark, USD millions.
        haircut: Haircut at the location, decimal in [0, 1).
        equity: True for the equity line, which the standby concentration limit caps.

    Raises:
        CollateralError: If a field is invalid.
    """

    line: str
    quantity: float
    unit_value: float
    haircut: float
    equity: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.line, str) or not self.line.strip():
            raise CollateralError("a collateral line names its security line")
        object.__setattr__(self, "quantity", _finite(self.quantity, "quantity"))
        object.__setattr__(self, "unit_value", _finite(self.unit_value, "unit value"))
        object.__setattr__(self, "haircut", _haircut(self.haircut, "haircut"))

    @property
    def market_value(self) -> float:
        """``q u``, USD millions."""
        return self.quantity * self.unit_value

    @property
    def value(self) -> float:
        """Collateral value ``q u (1 - h)``, USD millions."""
        return self.quantity * self.unit_value * (1.0 - self.haircut)

    @property
    def unit_collateral_value(self) -> float:
        """Collateral value of one unit, ``u (1 - h)``, USD millions."""
        return self.unit_value * (1.0 - self.haircut)

    def with_quantity(self, quantity: float) -> CollateralLine:
        """The same line with another quantity."""
        return CollateralLine(self.line, quantity, self.unit_value, self.haircut, self.equity)


@dataclass(frozen=True, slots=True)
class Coverage:
    """Coverage of an amount secured by the collateral at one location.

    Attributes:
        treasury_value: Securities other than equity after haircut, USD millions.
        equity_value: Equity after haircut, before the concentration cap, USD millions.
        equity_cap: Largest equity value counted, USD millions; None for no cap.
        cash: Cash collateral counted at its valuation, USD millions.
        requirement: Amount secured, USD millions.
    """

    treasury_value: float
    equity_value: float
    equity_cap: float | None
    cash: float
    requirement: float

    @property
    def equity_counted(self) -> float:
        """Equity value counted: ``min(E, cap)``."""
        if self.equity_cap is None:
            return self.equity_value
        return min(self.equity_value, self.equity_cap)

    @property
    def collateral(self) -> float:
        """Collateral counted: ``T + min(E, cap) + K``."""
        return self.treasury_value + self.equity_counted + self.cash

    @property
    def surplus(self) -> float:
        """Collateral counted less the requirement; negative when short."""
        return self.collateral - self.requirement

    @property
    def deficit(self) -> float:
        """``max(R - collateral, 0)``."""
        return max(-self.surplus, 0.0)

    @property
    def excess(self) -> float:
        """``max(collateral - R, 0)``."""
        return max(self.surplus, 0.0)

    def called(self, threshold: float) -> bool:
        """True when the deficit is at least the call threshold and positive."""
        threshold = _finite(threshold, "threshold")
        return self.deficit > 0.0 and self.deficit >= threshold - CALL_TOLERANCE

    def called_deficit(self, threshold: float) -> float:
        """The deficit when it is called, else zero."""
        return self.deficit if self.called(threshold) else 0.0

    def releasable_cash(self, held: float, valuation: float = 1.0) -> float:
        """Largest cash release keeping the location covered: ``min(held, excess / v)``."""
        held = _finite(held, "cash held")
        valuation = _finite(valuation, "valuation")
        if valuation == 0.0:
            return held
        return min(held, self.excess / valuation)

    def releasable_quantity(self, line: CollateralLine) -> float:
        """Largest quantity of a held line whose release keeps the location covered.

        For equity under a cap, equity above the cap counts nothing, so it is releasable
        before any excess is used: ``(excess + max(E - cap, 0)) / (u (1 - h))``. Capped at
        the quantity held.
        """
        unit = line.unit_collateral_value
        if unit == 0.0:
            return line.quantity
        room = self.excess
        if line.equity and self.equity_cap is not None:
            room += max(self.equity_value - self.equity_cap, 0.0)
        return min(line.quantity, room / unit)


def coverage(
    lines: Iterable[CollateralLine],
    requirement: float,
    *,
    cash: float = 0.0,
    cash_valuation: float = 1.0,
    equity_cap: float | None = None,
) -> Coverage:
    """Coverage of ``requirement`` by collateral lines and cash.

    Raises:
        CollateralError: If an amount is not finite or is negative.
    """
    items = tuple(lines)
    treasury = math.fsum(line.value for line in items if not line.equity)
    equity = math.fsum(line.value for line in items if line.equity)
    cap = None if equity_cap is None else _finite(equity_cap, "equity cap")
    return Coverage(
        treasury_value=treasury,
        equity_value=equity,
        equity_cap=cap,
        cash=_finite(cash, "cash") * _finite(cash_valuation, "cash valuation"),
        requirement=_finite(requirement, "requirement"),
    )


def standby_equity_cap(drawn: float, share: float) -> float:
    """Largest equity value after haircut counted in the standby pool: ``share x drawn``."""
    return _finite(share, "share") * _finite(drawn, "drawn amount")


def top_up_quantities(
    value: float, candidates: Sequence[CollateralLine], *, equity_headroom: float | None = None
) -> tuple[SecurityQuantity, ...]:
    """Quantities, taken in the order of ``candidates``, whose collateral value is
    ``value``; everything available when the candidates fall short.

    ``candidates`` hold the quantity available of each line. Equity counts at most
    ``equity_headroom`` (the cap less the equity already counted); equity beyond it is not
    taken.

    Raises:
        CollateralError: If the value or headroom is negative or not finite.
    """
    need = _finite(value, "value")
    headroom = None if equity_headroom is None else _finite(equity_headroom, "headroom")
    taken: list[SecurityQuantity] = []
    for line in candidates:
        if need <= 0.0:
            break
        unit = line.unit_collateral_value
        if unit <= 0.0 or line.quantity <= 0.0:
            continue
        room = need
        if line.equity and headroom is not None:
            room = min(room, headroom)
        if room <= 0.0:
            continue
        if room / unit <= line.quantity:
            quantity, delivered = room / unit, room
        else:
            quantity, delivered = line.quantity, line.quantity * unit
        taken.append(SecurityQuantity(line.line, quantity))
        need -= delivered
        if line.equity and headroom is not None:
            headroom -= delivered
    return tuple(taken)


def deliverable_value(
    candidates: Sequence[CollateralLine], *, equity_headroom: float | None = None
) -> float:
    """Collateral value of every candidate quantity, equity at most the headroom."""
    treasury = math.fsum(line.value for line in candidates if not line.equity)
    equity = math.fsum(line.value for line in candidates if line.equity)
    if equity_headroom is not None:
        equity = min(equity, _finite(equity_headroom, "headroom"))
    return treasury + equity


# Haircuts by location -------------------------------------------------------------------


def repo_haircuts(config: FundConfig, haircut: float) -> Mapping[str, float]:
    """Haircut of every line eligible for the repo pool: Treasuries only, one haircut."""
    value = _haircut(haircut, "repo haircut")
    return MappingProxyType({line.line_id: value for line in config.treasuries})


def standby_haircuts(config: FundConfig) -> Mapping[str, float]:
    """Contractual standby haircuts: Treasuries and the equity line."""
    terms = config.standby
    haircuts = {line.line_id: terms.treasury_haircut for line in config.treasuries}
    haircuts[config.equity.line_id] = terms.equity_haircut
    return MappingProxyType(haircuts)


def independent_amount_haircuts(config: FundConfig, dealer: str) -> Mapping[str, float]:
    """Haircut ``1 - valuation percentage`` of every Treasury eligible as independent
    amount for a dealer, by residual maturity at the as-of date; equity is ineligible."""
    terms = config.agreement(dealer).independent_amount
    haircuts: dict[str, float] = {}
    for line in config.treasuries:
        percentage = treasury_valuation_percentage(line, terms, config.time.as_of)
        if percentage > 0.0:
            haircuts[line.line_id] = 1.0 - percentage
    return MappingProxyType(haircuts)


# Lines held -----------------------------------------------------------------------------


def held_lines(
    holdings: Mapping[tuple[str, Location], float],
    flags: Mapping[tuple[str, Location, SaleStage], float],
    marks: Mapping[str, LineMark],
    location: Location,
    haircuts: Mapping[str, float],
    *,
    equity_line: str | None = None,
) -> tuple[CollateralLine, ...]:
    """Eligible lines held at a location, valued at the close of their marks.

    A pooled quantity whose sale has executed carries no value and is left out. Lines are
    in the order of ``haircuts``; lines with no quantity are omitted.

    Args:
        holdings: Quantity by (line, location), as ``Inventory.holdings``.
        flags: Sold flags by (line, pool, stage), as ``Inventory.flags``.
        marks: Line marks, as ``InstitutionState.line_marks``.
        location: The pool or custodian.
        haircuts: Haircut of each eligible line.
        equity_line: The equity line, marked as equity for the concentration cap.
    """
    lines: list[CollateralLine] = []
    for line, haircut in haircuts.items():
        quantity = holdings.get((line, location), 0.0)
        if location.is_pool:
            quantity -= flags.get((line, location, SaleStage.EXECUTED), 0.0)
        if quantity <= 0.0:
            continue
        lines.append(
            CollateralLine(
                line, quantity, close_unit_value(marks[line]), haircut, line == equity_line
            )
        )
    return tuple(lines)


def free_lines(
    holdings: Mapping[tuple[str, Location], float],
    marks: Mapping[str, LineMark],
    haircuts: Mapping[str, float],
    order: Sequence[str] | None = None,
    *,
    claimed: Mapping[str, float] | None = None,
    equity_line: str | None = None,
) -> tuple[CollateralLine, ...]:
    """Free eligible quantities, less those claimed for another use, in the given order
    (the order of ``haircuts`` by default), valued at the close of their marks."""
    taken = {} if claimed is None else claimed
    lines: list[CollateralLine] = []
    for line in haircuts if order is None else order:
        if line not in haircuts:
            continue
        quantity = holdings.get((line, FREE), 0.0) - taken.get(line, 0.0)
        if quantity <= 0.0:
            continue
        lines.append(
            CollateralLine(
                line, quantity, close_unit_value(marks[line]), haircuts[line], line == equity_line
            )
        )
    return tuple(lines)


def with_changes(
    lines: Sequence[CollateralLine],
    changes: Mapping[str, float],
    marks: Mapping[str, LineMark],
    haircuts: Mapping[str, float],
    *,
    equity_line: str | None = None,
) -> tuple[CollateralLine, ...]:
    """``lines`` with signed quantity changes applied; a line not held is added at the
    close of its mark, and an ineligible line counts nothing.

    Raises:
        CollateralError: If a change takes a quantity below zero.
    """
    by_line = {line.line: line for line in lines}
    for line, change in changes.items():
        if line not in haircuts:
            continue
        current = by_line.get(line)
        if current is None:
            current = CollateralLine(
                line, 0.0, close_unit_value(marks[line]), haircuts[line], line == equity_line
            )
        quantity = current.quantity + change
        if quantity < -1e-12:
            raise CollateralError(f"{line}: the change leaves {quantity:.15g} at the location")
        by_line[line] = current.with_quantity(max(quantity, 0.0))
    return tuple(line for line in by_line.values() if line.quantity > 0.0)


# Amounts secured, from ledger balances --------------------------------------------------


def _balance(balances: Mapping[Account, float], account: Account) -> float:
    return balances.get(account, 0.0)


def repo_principal(balances: Mapping[Account, float], config: FundConfig) -> float:
    """Repo principal outstanding, every tranche and incremental borrowing."""
    tranches = math.fsum(
        _balance(balances, Account(AccountType.REPO_PRINCIPAL, tranche.tranche_id))
        for tranche in config.repo.tranches
    )
    return tranches + _balance(balances, Account(AccountType.INCREMENTAL_BORROWING))


def repo_accrued_interest(balances: Mapping[Account, float], config: FundConfig) -> float:
    """Interest accrued and unpaid on every repo tranche and on incremental borrowing."""
    keys = [tranche.tranche_id for tranche in config.repo.tranches] + [INCREMENTAL]
    return math.fsum(
        _balance(balances, Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, key))
        for key in keys
    )


def repo_secured_amount(balances: Mapping[Account, float], config: FundConfig) -> float:
    """Principal plus accrued interest secured by the repo pool, before any pro forma."""
    return repo_principal(balances, config) + repo_accrued_interest(balances, config)


def standby_drawn(balances: Mapping[Account, float]) -> float:
    """Standby amount drawn."""
    return _balance(balances, Account(AccountType.STANDBY_DRAWN))


def standby_secured_amount(balances: Mapping[Account, float]) -> float:
    """Drawn amount plus accrued standby interest, before any pro forma."""
    accrued = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, STANDBY_INTEREST_CONTRACT)
    return standby_drawn(balances) + _balance(balances, accrued)


def cash_collateral_account(location: Location) -> Account:
    """Asset account of the cash collateral held at a location.

    Raises:
        CollateralError: If the location holds no cash collateral.
    """
    if location == REPO_POOL:
        return Account(AccountType.CASH_MARGIN_REPO_LENDER)
    if location == STANDBY_POOL:
        return Account(AccountType.CASH_MARGIN_STANDBY_LENDER)
    if location.kind is LocationKind.CUSTODIAN and location.dealer is not None:
        return Account(AccountType.CASH_INDEPENDENT_AMOUNT, location.dealer)
    raise CollateralError(f"no cash collateral is held at {location.label()}")


def cash_collateral(balances: Mapping[Account, float], location: Location) -> float:
    """Cash collateral held at a location, USD millions."""
    return _balance(balances, cash_collateral_account(location))


def uncommitted_capacity(
    availability: float, balances: Mapping[Account, float], config: FundConfig
) -> float:
    """New incremental borrowing permitted on a day:
    ``kappa x max(cap - repo principal outstanding, 0)``, the principal read from the
    ledger at the decision position (amounts due that day included)."""
    kappa = _finite(availability, "availability")
    if kappa > 1.0:
        raise CollateralError(f"availability must be at most 1, got {kappa}")
    headroom = config.uncommitted_cap - repo_principal(balances, config)
    return kappa * max(headroom, 0.0)


def unwind_prepayment(net_proceeds: float, lender_dues: float, overnight_principal: float) -> float:
    """Overnight principal prepaid by unwind proceeds: what is left after the amounts due
    to the lender in the securities window, at most the overnight principal remaining."""
    left = _finite(net_proceeds, "net proceeds") - _finite(lender_dues, "dues")
    return min(max(left, 0.0), _finite(overnight_principal, "overnight principal"))


def forthcoming_deficit_cash(deficit_cash: float, elected_value: float) -> float:
    """Cash part of a coverage deficit called today still to be paid at the cash deadline:
    ``max(D - S, 0)``, with ``D`` the cash obligation notified at the notifications and
    ``S`` the value, after haircut at today's terms, of the securities elected against it
    at the decision.

    Every coverage test made at the decision on a day a deficit is called counts this
    amount as cash collateral at the location: delivered in securities or in cash, the
    deficit is met by the end of the day or the path fails.

    Raises:
        CollateralError: If an amount is negative or not finite.
    """
    return max(_finite(deficit_cash, "deficit cash") - _finite(elected_value, "elected"), 0.0)


def interest(balance: float, annual_rate: float, start: dt.date, end: dt.date) -> float:
    """Simple ACT/360 interest on a balance from ``start`` to ``end``, USD millions.

    Interest accrued at the open of day ``t`` covers the calendar days from the previous
    business day, at the overnight rate of that day's close plus the contract spread.

    Raises:
        CollateralError: If the balance is negative or not finite, the rate is not finite,
            or ``end`` precedes ``start``.
    """
    amount = _finite(balance, "balance")
    rate = _finite(annual_rate, "rate", minimum=None)
    if end < start:
        raise CollateralError("an accrual period cannot end before it starts")
    return amount * rate * act_360(start, end)


# Releases outstanding ---------------------------------------------------------------------

COLLATERAL_RELEASE: Final = "collateral_release"
"""Subject of the notice a secured contract gives when it accepts a release of collateral:
``(location label, line or None for cash, amount, completion day)``."""


def release_move_day(request_day: int, lag_days: int) -> int | None:
    """Day at whose securities deadline released securities leave their location, so that
    they are free ``lag_days`` business days after the request: ``request + lag - 1``.
    None for a lag of zero: they leave at the request and are free at once.

    Raises:
        CollateralError: If a day or the lag is not a non-negative integer.
    """
    for name, value in (("request day", request_day), ("lag", lag_days)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise CollateralError(f"{name} must be a non-negative integer, got {value!r}")
    return None if lag_days == 0 else request_day + lag_days - 1


def _location_of(label: str) -> Location:
    if label.startswith(f"{LocationKind.CUSTODIAN}[") and label.endswith("]"):
        return Location(LocationKind.CUSTODIAN, label[len(str(LocationKind.CUSTODIAN)) + 1 : -1])
    try:
        return Location(LocationKind(label))
    except ValueError:
        raise CollateralError(f"no location is labelled {label!r}") from None


@dataclass(frozen=True, slots=True)
class CollateralRelease:
    """Collateral released by a pool or custodian and not yet back with the fund.

    Released securities stay at their location until the securities deadline of
    ``completion_day`` and are free from the next business day; released cash stays in the
    location's cash collateral account until it is paid at the start of the securities
    window of ``completion_day``. Until then neither counts as collateral at the location,
    nor as the fund's free resource.

    Attributes:
        location: The pool or custodian.
        line: Security line released; None for cash.
        amount: Quantity, line units, or cash, USD millions; positive.
        completion_day: Day the securities leave the location or the cash is paid.

    Raises:
        CollateralError: If a field is invalid.
    """

    location: Location
    line: str | None
    amount: float
    completion_day: int

    def __post_init__(self) -> None:
        if not isinstance(self.location, Location) or not (
            self.location.is_pool or self.location.kind is LocationKind.CUSTODIAN
        ):
            raise CollateralError(
                f"collateral is released by a pool or custodian, not {self.location!r}"
            )
        if self.line is not None and not (isinstance(self.line, str) and self.line.strip()):
            raise CollateralError("a release names its line, or None for cash")
        if not _finite(self.amount, "amount") > 0.0:
            raise CollateralError("a release is of a positive amount")
        if isinstance(self.completion_day, bool) or not isinstance(self.completion_day, int):
            raise CollateralError("the completion day is a day index")

    def notice_value(self) -> TermValue:
        """Content of the release notice."""
        return (self.location.label(), self.line, self.amount, self.completion_day)

    @classmethod
    def from_notice_value(cls, value: TermValue) -> CollateralRelease:
        """The release a notice states.

        Raises:
            CollateralError: If the content is malformed.
        """
        if not isinstance(value, tuple | list) or len(value) != 4:
            raise CollateralError(f"malformed release notice {value!r}")
        label, line, amount, day = value
        if not isinstance(label, str) or not (line is None or isinstance(line, str)):
            raise CollateralError(f"malformed release notice {value!r}")
        if isinstance(amount, bool) or not isinstance(amount, int | float):
            raise CollateralError(f"malformed release notice {value!r}")
        if isinstance(day, bool) or not isinstance(day, int):
            raise CollateralError(f"malformed release notice {value!r}")
        return cls(_location_of(label), line, float(amount), day)


def give_release(context: StepContext, source: str, release: CollateralRelease) -> None:
    """Give the notice of an accepted release, observed from the next decision. Securities
    leaving their location at the securities deadline of the day of the notice are free at
    every later decision and are not notified."""
    if release.line is not None and release.completion_day <= context.day:
        return
    context.give_notice(source, COLLATERAL_RELEASE, release.notice_value())


def outstanding_releases(
    notices: Sequence[Notice], location: Location, day: int
) -> tuple[CollateralRelease, ...]:
    """Releases at a location noticed before ``day`` and not complete at its decision:
    securities leaving at the securities deadline of ``day`` or later, cash paid at the
    start of the securities window of ``day`` or later. A release accepted at the decision
    of ``day`` itself is a pending change of that decision, not an outstanding release."""
    releases: list[CollateralRelease] = []
    for notice in notices:
        if notice.subject != COLLATERAL_RELEASE or notice.day >= day:
            continue
        release = CollateralRelease.from_notice_value(notice.value)
        if release.location == location and release.completion_day >= day:
            releases.append(release)
    return tuple(releases)


def released_quantities(
    notices: Sequence[Notice], location: Location, day: int
) -> dict[str, float]:
    """Quantity of each line released at a location and still there at ``day``'s decision,
    line units."""
    totals: dict[str, list[float]] = {}
    for release in outstanding_releases(notices, location, day):
        if release.line is not None:
            totals.setdefault(release.line, []).append(release.amount)
    return {line: math.fsum(values) for line, values in totals.items()}


def released_cash(notices: Sequence[Notice], location: Location, day: int) -> float:
    """Cash released at a location and not yet paid at ``day``'s decision, USD millions."""
    return math.fsum(
        release.amount
        for release in outstanding_releases(notices, location, day)
        if release.line is None
    )


# Coverage-deficit election --------------------------------------------------------------


def elect_securities(
    context: StepContext, cash_identifier: str, elected_value: float, identifier: str
) -> Obligation:
    """Move the elected part of a called deficit from its cash obligation to a securities
    obligation, at the decision position.

    The cash obligation, notified at the notifications of the day, is reduced by the
    elected value, or discharged when the election covers it to within ``CALL_TOLERANCE``:
    a value short of the cash amount by no more than that representation guard is taken as
    the whole amount, so that no cash remainder of rounding residue is left due, paid and
    carried as cash collateral earning interest. The securities obligation
    of the matching class (repo pool top-up, standby pool top-up or independent-amount
    delivery), with the same day, counterparty and contract, is notified for the elected
    value. Called once per election; a second election on the same deficit reduces what
    remains.

    Args:
        context: The decision context.
        cash_identifier: Identifier of the outstanding deficit cash obligation.
        elected_value: Value elected in securities, USD millions after the location's
            haircuts at the marks of the test; positive and at most the cash amount.
        identifier: Identifier of the new securities obligation.

    Returns:
        The securities obligation notified.

    Raises:
        CollateralError: If the context is not the decision, the obligation is not a
            deficit cash obligation or the value is out of range.
    """
    if context.position is not EventPosition.DECISION:
        raise CollateralError("an election is made at the decision position")
    cash = context.book.get(cash_identifier)
    top_up = DEFICIT_TOP_UPS.get(cash.kind)
    if top_up is None:
        raise CollateralError(f"{cash_identifier} is not the cash part of a coverage deficit")
    value = _finite(elected_value, "elected value")
    if not 0.0 < value <= cash.amount + CALL_TOLERANCE:
        raise CollateralError(
            f"an election of {value!r} must be positive and at most the deficit {cash.amount!r}"
        )
    if value >= cash.amount - CALL_TOLERANCE:
        value = cash.amount
    securities = Obligation(
        identifier=identifier,
        day=cash.day,
        kind=top_up,
        counterparty=cash.counterparty,
        amount=value,
        form=ObligationForm.SECURITIES,
        contract=cash.contract,
    )
    if value >= cash.amount:
        context.discharge_obligation(cash.identifier)
    else:
        remaining = cash.amount - value
        legs = _scaled_legs(cash, remaining)
        context.reduce_obligation(cash.reduced_to(remaining, legs))
    context.add_obligation(securities)
    return securities


def _scaled_legs(obligation: Obligation, amount: float) -> tuple[SettlementLeg, ...]:
    """Legs of a single-leg deficit obligation at a new amount."""
    if len(obligation.settlement) != 1:
        raise CollateralError(f"{obligation.identifier}: a deficit is settled by one leg")
    leg = obligation.settlement[0]
    return (SettlementLeg(leg.category, leg.debit, amount, leg.credit),)
