"""Obligations of the fund and the book that orders and settles them.

Every obligation class has one settlement position in the timed event order and one rank in
the payment order. The settlement order and the failure priority are the same list:

Securities window, judged at the securities deadline:

====  =====================================  ========  =======================================
Rank  Class                                  Position  Within the class
====  =====================================  ========  =======================================
1     Overnight repo principal not rolled    6c        order of notification
      and overnight interest
2     Incremental borrowing not rolled and   6c        order of notification
      its interest
3     Term repo principal and interest       6c        order of notification
4     Standby interest                       6c        order of notification
5     Standby principal                      6c        order of notification
6     Securities top-up of the repo pool     6d        order of notification
7     Securities top-up of the standby pool  6d        order of notification
8     Independent amount in securities       6e        dealer identifier
====  =====================================  ========  =======================================

Cash deadline:

====  =====================================  ========  =======================================
9     Repo coverage deficit, cash part       9         order of notification
10    Standby coverage deficit, cash part    9         order of notification
11    Independent-amount deficit, cash part  9         dealer identifier
12    Variation margin                       9         larger amount first, ties by dealer
                                                       identifier
13    Close-out amount owed by the fund      9         order of notification
14    Interest on collateral                 9         order of notification
15    Commitment fee                         9         order of notification
====  =====================================  ========  =======================================

A cash obligation carries the ledger entries that settle it: one or more legs, each a cash
outflow category crediting free cash, whose amounts sum to the obligation. It may also carry
transfer legs, posted atomically with its cash legs, that move no free cash: the return of
received variation margin held restricted, which settles with the call it belongs to. An
obligation made of transfer legs alone has a cash amount of zero; it needs no free cash and
is settled at its rank unless an earlier obligation at the deadline has failed. Within the
variation-margin class the order is by the amount transferred to the dealer, the cash
amount plus the transfer legs. A securities
obligation is settled from free eligible inventory by the handler of the component that
created it; its amount is the value to deliver, USD millions after haircut.

Every obligation due on a day is notified by the decision position of that day. An amount
due may be reduced, or discharged without cash, only strictly before its settlement
position; at its position it is paid in full or not at all. Amounts are USD millions.

Grace. An obligation not met at its position may be marked overdue instead of failed when
a grace period covers it; it is then judged again at the same position on a later business
day, before the obligations of its class due that day, and is either paid in full (cured)
or failed there. When another obligation fails first, at the same deadline after it or at a
later moment, an overdue obligation is recorded unpaid at that failure. Overdue obligations
never arise unless a grace period is configured.

Void. A margin call or other amount owed to a dealer that defaults before it is settled is
void at the open of the default day: an outstanding obligation strictly before its
position, or an overdue one, is marked void and nothing is paid on it. A void obligation is
neither due, overdue nor unpaid past its deadline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from marginbound.institution.accounts import FREE_CASH, Account
from marginbound.institution.ledger import CashDirection, Entry, EntryCategory, LedgerError
from marginbound.institution.positions import EventPosition, Moment, MomentError
from marginbound.simulation.errors import ObligationError
from marginbound.simulation.plain import PlainValue, to_plain

AMOUNT_TOLERANCE: Final = 1e-12
"""Largest accepted gap between an obligation's amount and the sum of its legs, relative to
``max(1, amount)``."""
LATEST_NOTIFICATION: Final = EventPosition.DECISION
"""Latest position, on its due day, at which an obligation may be notified."""


class ObligationForm(StrEnum):
    """How an obligation is met."""

    CASH = "cash"
    SECURITIES = "securities"


class WithinClassOrder(StrEnum):
    """Order of the obligations of one class at its position."""

    NOTIFICATION = "notification"
    """In the order notified."""
    COUNTERPARTY = "counterparty"
    """By counterparty identifier."""
    LARGER_AMOUNT_FIRST = "larger_amount_first"
    """Larger amount first; equal amounts by counterparty identifier."""


class ObligationKind(StrEnum):
    """Obligation classes, declared in settlement order."""

    OVERNIGHT_REPO = "overnight_repo"
    """Overnight principal not rolled and overnight interest, net of interest earned on cash
    margin."""
    INCREMENTAL_BORROWING = "incremental_borrowing"
    """Incremental borrowing not rolled and its interest."""
    TERM_REPO = "term_repo"
    """Term principal and interest at maturity."""
    STANDBY_INTEREST = "standby_interest"
    STANDBY_PRINCIPAL = "standby_principal"
    REPO_POOL_TOP_UP = "repo_pool_top_up"
    """Securities delivered to the repo pool against a coverage deficit."""
    STANDBY_POOL_TOP_UP = "standby_pool_top_up"
    """Securities delivered to the standby pool against a coverage deficit."""
    INDEPENDENT_AMOUNT_DELIVERY = "independent_amount_delivery"
    """Securities delivered as independent amount to the custodian of a dealer."""
    REPO_DEFICIT_CASH = "repo_deficit_cash"
    """Cash part of a repo-pool coverage deficit."""
    STANDBY_DEFICIT_CASH = "standby_deficit_cash"
    """Cash part of a standby-pool coverage deficit."""
    INDEPENDENT_AMOUNT_DEFICIT_CASH = "independent_amount_deficit_cash"
    """Cash part of an independent-amount coverage deficit."""
    VARIATION_MARGIN = "variation_margin"
    """Variation margin delivered or returned by the fund."""
    CLOSE_OUT = "close_out"
    """Close-out amount owed by the fund."""
    COLLATERAL_INTEREST = "collateral_interest"
    """Interest on collateral owed by the fund."""
    COMMITMENT_FEE = "commitment_fee"

    @property
    def rank(self) -> int:
        """Rank in the settlement order, 1 for the first class."""
        return _RANKS[self]

    @property
    def position(self) -> EventPosition:
        """Position of the event order at which the class is settled."""
        return _POSITIONS[self]

    @property
    def form(self) -> ObligationForm:
        """How obligations of the class are met."""
        return _FORMS[self]

    @property
    def within_class_order(self) -> WithinClassOrder:
        """Order of the obligations of the class at its position."""
        return _WITHIN.get(self, WithinClassOrder.NOTIFICATION)

    @property
    def in_securities_window(self) -> bool:
        """True for a class judged at the securities deadline."""
        return self.position < EventPosition.SECURITIES_DEADLINE


_RANKS: Final[dict[ObligationKind, int]] = {
    kind: rank for rank, kind in enumerate(ObligationKind, 1)
}
_SECURED_FUNDING: Final = (
    ObligationKind.OVERNIGHT_REPO,
    ObligationKind.INCREMENTAL_BORROWING,
    ObligationKind.TERM_REPO,
    ObligationKind.STANDBY_INTEREST,
    ObligationKind.STANDBY_PRINCIPAL,
)
_TOP_UPS: Final = (ObligationKind.REPO_POOL_TOP_UP, ObligationKind.STANDBY_POOL_TOP_UP)
_POSITIONS: Final[dict[ObligationKind, EventPosition]] = {
    **dict.fromkeys(_SECURED_FUNDING, EventPosition.SECURED_FUNDING_PAYMENTS),
    **dict.fromkeys(_TOP_UPS, EventPosition.SECURITIES_TOP_UPS),
    ObligationKind.INDEPENDENT_AMOUNT_DELIVERY: EventPosition.INDEPENDENT_AMOUNT_DELIVERIES,
    **{
        kind: EventPosition.CASH_DEADLINE
        for kind in ObligationKind
        if _RANKS[kind] > _RANKS[ObligationKind.INDEPENDENT_AMOUNT_DELIVERY]
    },
}
_FORMS: Final[dict[ObligationKind, ObligationForm]] = {
    kind: (
        ObligationForm.SECURITIES
        if kind in (*_TOP_UPS, ObligationKind.INDEPENDENT_AMOUNT_DELIVERY)
        else ObligationForm.CASH
    )
    for kind in ObligationKind
}
_WITHIN: Final[dict[ObligationKind, WithinClassOrder]] = {
    ObligationKind.INDEPENDENT_AMOUNT_DELIVERY: WithinClassOrder.COUNTERPARTY,
    ObligationKind.INDEPENDENT_AMOUNT_DEFICIT_CASH: WithinClassOrder.COUNTERPARTY,
    ObligationKind.VARIATION_MARGIN: WithinClassOrder.LARGER_AMOUNT_FIRST,
}
SECURITIES_WINDOW_POSITIONS: Final = (
    EventPosition.SECURED_FUNDING_PAYMENTS,
    EventPosition.SECURITIES_TOP_UPS,
    EventPosition.INDEPENDENT_AMOUNT_DELIVERIES,
)
"""Positions of the securities window at which obligations are settled, in order."""


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ObligationError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _amount(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ObligationError(f"{name} must be a number, got {value!r}")
    if not (math.isfinite(value) and value > 0.0):
        raise ObligationError(f"{name} must be finite and strictly positive, got {value}")
    return float(value)


@dataclass(frozen=True, slots=True)
class SettlementLeg:
    """One ledger entry of the cash settlement of an obligation.

    Attributes:
        category: Cash outflow category of the free-cash identity.
        debit: Account debited: the liability paid down or the collateral asset raised.
        amount: Amount of the leg, USD millions, strictly positive.
        credit: Account credited; free cash.

    Raises:
        ObligationError: If the category is not a cash outflow, the credit is not free
            cash, or the amount is not finite and positive.
    """

    category: EntryCategory
    debit: Account
    amount: float
    credit: Account = FREE_CASH

    def __post_init__(self) -> None:
        if not isinstance(self.category, EntryCategory):
            raise ObligationError(f"category must be an EntryCategory, got {self.category!r}")
        if self.category.cash_direction is not CashDirection.OUTFLOW:
            raise ObligationError(f"{self.category} is not a cash outflow")
        if self.credit != FREE_CASH:
            raise ObligationError("a cash settlement leg credits free cash")
        if not isinstance(self.debit, Account):
            raise ObligationError(f"debit must be an Account, got {self.debit!r}")
        _amount(self.amount, "leg amount")


@dataclass(frozen=True, slots=True)
class TransferLeg:
    """One ledger entry posted with the settlement of an obligation that moves no free cash.

    Attributes:
        category: A non-cash category with a fixed pair of accounts, the return of received
            margin held restricted (``RESTRICTED_MARGIN_RETURNED``).
        debit: Account debited.
        credit: Account credited.
        amount: Amount of the leg, USD millions, strictly positive.

    Raises:
        ObligationError: If the category moves free cash or is not the return of restricted
            margin, or the amount is not finite and positive.
    """

    category: EntryCategory
    debit: Account
    credit: Account
    amount: float

    def __post_init__(self) -> None:
        if self.category is not EntryCategory.RESTRICTED_MARGIN_RETURNED:
            raise ObligationError(
                f"a transfer leg returns restricted margin, not {self.category!r}"
            )
        for name in ("debit", "credit"):
            if not isinstance(getattr(self, name), Account):
                raise ObligationError(f"{name} must be an Account, got {getattr(self, name)!r}")
        if FREE_CASH in (self.debit, self.credit):
            raise ObligationError("a transfer leg moves no free cash")
        _amount(self.amount, "transfer amount")


@dataclass(frozen=True, slots=True)
class Obligation:
    """A contractual payment or delivery owed by the fund.

    Attributes:
        identifier: Unique identifier on the path.
        day: Day index on which it is due; at least 1.
        kind: Obligation class; fixes the settlement position and rank.
        counterparty: Party owed: lender, dealer or facility.
        amount: Amount due, USD millions: cash for a cash obligation, value after haircut
            for a securities obligation.
        form: Cash or securities; must be the form of the class.
        contract: Reference of the contract that creates the obligation.
        settlement: Ledger legs of a cash obligation, summing to the amount; empty for a
            securities obligation.
        transfers: Ledger legs posted with the cash legs that move no free cash; empty
            unless the obligation returns received margin held restricted.

    Raises:
        ObligationError: If a field is invalid, the form differs from the class, the legs
            do not sum to the amount, or a leg does not form a valid ledger entry. The
            amount is strictly positive, except that a cash obligation made of transfer
            legs alone has an amount of zero.
    """

    identifier: str
    day: int
    kind: ObligationKind
    counterparty: str
    amount: float
    form: ObligationForm
    contract: str
    settlement: tuple[SettlementLeg, ...] = ()
    transfers: tuple[TransferLeg, ...] = ()

    def __post_init__(self) -> None:
        _text(self.identifier, "identifier")
        _text(self.counterparty, "counterparty")
        _text(self.contract, "contract")
        if isinstance(self.day, bool) or not isinstance(self.day, int) or self.day < 1:
            raise ObligationError(f"an obligation is due on a day of at least 1, not {self.day!r}")
        if not isinstance(self.kind, ObligationKind):
            raise ObligationError(f"kind must be an ObligationKind, got {self.kind!r}")
        if self.form is not self.kind.form:
            raise ObligationError(f"{self.kind} is met in {self.kind.form}, not {self.form}")
        object.__setattr__(self, "settlement", tuple(self.settlement))
        object.__setattr__(self, "transfers", tuple(self.transfers))
        if not all(isinstance(leg, SettlementLeg) for leg in self.settlement):
            raise ObligationError("settlement legs must be SettlementLeg values")
        if not all(isinstance(leg, TransferLeg) for leg in self.transfers):
            raise ObligationError("transfer legs must be TransferLeg values")
        if self.form is ObligationForm.SECURITIES:
            _amount(self.amount, "amount")
            if self.settlement or self.transfers:
                raise ObligationError(
                    "a securities obligation has no cash settlement or transfer legs"
                )
            return
        if not self.settlement:
            if not self.transfers:
                raise ObligationError("a cash obligation names the ledger entries that settle it")
            if (
                isinstance(self.amount, bool)
                or not isinstance(self.amount, int | float)
                or self.amount != 0.0
            ):
                raise ObligationError(
                    f"an obligation of transfer legs alone has a cash amount of zero, not "
                    f"{self.amount!r}"
                )
            self.entries()
            return
        amount = _amount(self.amount, "amount")
        total = math.fsum(leg.amount for leg in self.settlement)
        if abs(total - amount) > AMOUNT_TOLERANCE * max(1.0, amount):
            raise ObligationError(f"settlement legs sum to {total!r}, not the amount {amount!r}")
        self.entries()

    @property
    def position(self) -> EventPosition:
        """Settlement position of the obligation."""
        return self.kind.position

    @property
    def transferred(self) -> float:
        """Amount transferred to the counterparty: the cash amount plus the transfer legs,
        USD millions."""
        return math.fsum((self.amount, *(leg.amount for leg in self.transfers)))

    @property
    def moment(self) -> Moment:
        """Day and position at which the obligation is paid or fails."""
        return Moment(self.day, self.position)

    def entries(self, day: int | None = None) -> tuple[Entry, ...]:
        """Ledger entries that settle a cash obligation at its position; empty for securities.

        Args:
            day: Day of settlement; the due day by default, a later day for an overdue
                obligation cured within its grace period.

        Raises:
            ObligationError: If a leg does not form a valid ledger entry or the day precedes
                the due day.
        """
        settled = self.day if day is None else day
        if isinstance(settled, bool) or not isinstance(settled, int) or settled < self.day:
            raise ObligationError(f"{self.identifier} settles on or after day {self.day}")
        legs: tuple[SettlementLeg | TransferLeg, ...] = (*self.settlement, *self.transfers)
        try:
            return tuple(
                Entry(
                    day=settled,
                    position=self.position,
                    category=leg.category,
                    debit=leg.debit,
                    credit=leg.credit,
                    amount=leg.amount,
                    contract=self.contract,
                    memo=f"{self.kind} {self.identifier}",
                )
                for leg in legs
            )
        except LedgerError as error:
            raise ObligationError(f"{self.identifier}: {error}") from error

    def reduced_to(self, amount: float, settlement: tuple[SettlementLeg, ...] = ()) -> Obligation:
        """The same obligation with a smaller amount and, for cash, its new legs."""
        return Obligation(
            identifier=self.identifier,
            day=self.day,
            kind=self.kind,
            counterparty=self.counterparty,
            amount=amount,
            form=self.form,
            contract=self.contract,
            settlement=settlement,
            transfers=self.transfers,
        )

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the obligation."""
        return {
            "identifier": self.identifier,
            "day": self.day,
            "kind": str(self.kind),
            "rank": self.kind.rank,
            "position": self.position.name.lower(),
            "step": self.position.step,
            "counterparty": self.counterparty,
            "amount": self.amount,
            "form": str(self.form),
            "contract": self.contract,
            "settlement": [to_plain(leg) for leg in self.settlement],
            "transfers": [to_plain(leg) for leg in self.transfers],
        }


class ObligationStatus(StrEnum):
    """Status of an obligation in the book."""

    OUTSTANDING = "outstanding"
    """Not yet judged."""
    PAID = "paid"
    """Paid or delivered in full at its position, or discharged before it."""
    FAILED = "failed"
    """The liquidity failure of the path: the first obligation not met in full."""
    UNPAID = "unpaid"
    """Due at a deadline at which an earlier obligation failed; not the cause."""
    OVERDUE = "overdue"
    """Not met at its position and within a grace period: unpaid past its deadline, to be
    cured or failed at the same position on a later business day."""
    VOID = "void"
    """Owed to a dealer that defaulted before it was settled: void, nothing is paid."""


@dataclass(frozen=True, slots=True)
class ObligationRecord:
    """An obligation with its history in the book.

    Attributes:
        obligation: The obligation as it stands (after any reduction).
        sequence: Order of notification on the path, from 0.
        notified: Moment at which it was notified.
        status: Status in the book.
        resolved: Moment at which it was paid, discharged, failed, recorded unpaid or
            made void.
        original_amount: Amount at notification, USD millions.
        reductions: Number of reductions before settlement.
        discharged: True when it was settled without cash before its position.
        overdue: Moment at which it was not met and became overdue within a grace period;
            None when it never was.
    """

    obligation: Obligation
    sequence: int
    notified: Moment
    status: ObligationStatus
    resolved: Moment | None
    original_amount: float
    reductions: int
    discharged: bool
    overdue: Moment | None = None

    def as_record(self) -> dict[str, PlainValue]:
        """Plain-data form of the record."""
        record = self.obligation.as_record()
        record.update(
            {
                "sequence": self.sequence,
                "notified": to_plain(self.notified),
                "status": str(self.status),
                "resolved": to_plain(self.resolved),
                "original_amount": self.original_amount,
                "reductions": self.reductions,
                "discharged": self.discharged,
                "overdue": to_plain(self.overdue),
            }
        )
        return record


@dataclass(slots=True)
class _Slot:
    obligation: Obligation
    sequence: int
    notified: Moment
    original_amount: float
    status: ObligationStatus = ObligationStatus.OUTSTANDING
    resolved: Moment | None = None
    reductions: int = 0
    discharged: bool = False
    overdue: Moment | None = None

    def record(self) -> ObligationRecord:
        return ObligationRecord(
            obligation=self.obligation,
            sequence=self.sequence,
            notified=self.notified,
            status=self.status,
            resolved=self.resolved,
            original_amount=self.original_amount,
            reductions=self.reductions,
            discharged=self.discharged,
            overdue=self.overdue,
        )


def settlement_key(obligation: Obligation, sequence: int) -> tuple[int, int, float, str, int]:
    """Sort key placing an obligation in the settlement order of its day.

    Day, class rank, then the order within the class: the amount transferred (larger first)
    for variation margin, the counterparty identifier for the dealer-keyed classes and for
    equal variation-margin amounts, and the order of notification last.
    """
    rule = obligation.kind.within_class_order
    amount = -obligation.transferred if rule is WithinClassOrder.LARGER_AMOUNT_FIRST else 0.0
    party = obligation.counterparty if rule is not WithinClassOrder.NOTIFICATION else ""
    return (obligation.day, obligation.kind.rank, amount, party, sequence)


def judgement_key(obligation: Obligation, sequence: int) -> tuple[int, int, float, str, int]:
    """Sort key of the obligations judged at one position of one day: class rank, then the
    due day (an overdue obligation before the class's obligations due that day), then the
    order within the class and the order of notification."""
    day, rank, amount, party, order = settlement_key(obligation, sequence)
    return (rank, day, amount, party, order)


def _moment(at: object) -> Moment:
    if not isinstance(at, Moment):
        raise ObligationError(f"expected a Moment, got {at!r}")
    return at


class ObligationBook:
    """Every obligation notified on a path, with its status.

    Invalid use raises ObligationError and leaves the book unchanged.
    """

    __slots__ = ("_last", "_slots")

    def __init__(self) -> None:
        self._slots: dict[str, _Slot] = {}
        self._last: Moment | None = None

    # Changes ------------------------------------------------------------------------

    def add(self, obligation: Obligation, at: Moment) -> None:
        """Notify an obligation at a moment.

        Raises:
            ObligationError: If the identifier is already used, the moment precedes the
                last notification, or it is later than the decision position of the due day.
        """
        if not isinstance(obligation, Obligation):
            raise ObligationError(f"expected an Obligation, got {obligation!r}")
        at = _moment(at)
        if obligation.identifier in self._slots:
            raise ObligationError(f"obligation {obligation.identifier!r} is already in the book")
        if self._last is not None and at < self._last:
            raise ObligationError(
                f"notification at {at.label()} precedes the last at {self._last.label()}"
            )
        latest = Moment(obligation.day, LATEST_NOTIFICATION)
        if at > latest:
            raise ObligationError(
                f"{obligation.identifier} due on day {obligation.day} must be notified by "
                f"{latest.label()}, not {at.label()}"
            )
        self._slots[obligation.identifier] = _Slot(
            obligation, len(self._slots), at, obligation.amount
        )
        self._last = at

    def _outstanding_before(self, identifier: str, at: Moment) -> _Slot:
        slot = self._slot(identifier)
        at = _moment(at)
        if slot.status is not ObligationStatus.OUTSTANDING:
            raise ObligationError(f"{identifier} is {slot.status}, not outstanding")
        if not at < slot.obligation.moment:
            raise ObligationError(
                f"{identifier} can change only before {slot.obligation.moment.label()}, "
                f"not at {at.label()}"
            )
        if at < slot.notified:
            raise ObligationError(f"{identifier} was notified at {slot.notified.label()}")
        return slot

    def reduce(self, revised: Obligation, at: Moment) -> None:
        """Replace an outstanding obligation by the same obligation with a smaller amount.

        Resources applied against an amount due before its position, such as unwind
        proceeds, reduce it; the reduced amount is then paid in full or not at all.

        Raises:
            ObligationError: If the obligation is unknown or not outstanding, the moment is
                not strictly before its settlement position, a term other than the amount
                and the legs differs, or the amount does not fall.
        """
        if not isinstance(revised, Obligation):
            raise ObligationError(f"expected an Obligation, got {revised!r}")
        slot = self._outstanding_before(revised.identifier, at)
        current = slot.obligation
        same_terms = (
            revised.day == current.day
            and revised.kind is current.kind
            and revised.counterparty == current.counterparty
            and revised.form is current.form
            and revised.contract == current.contract
        )
        if not same_terms:
            raise ObligationError(f"{revised.identifier}: only the amount and legs can be reduced")
        if not revised.amount < current.amount:
            raise ObligationError(
                f"{revised.identifier}: {revised.amount!r} is not below {current.amount!r}"
            )
        slot.obligation = revised
        slot.reductions += 1

    def discharge(self, identifier: str, at: Moment) -> None:
        """Mark an outstanding obligation paid before its position, without cash from the
        payment rule: the component that discharges it has posted the settlement.

        Raises:
            ObligationError: If the obligation is unknown or not outstanding, or the moment
                is not strictly before its settlement position.
        """
        slot = self._outstanding_before(identifier, at)
        slot.status = ObligationStatus.PAID
        slot.resolved = at
        slot.discharged = True

    def void(self, identifier: str, at: Moment) -> None:
        """Mark void an obligation not yet settled: outstanding and strictly before its
        settlement position, or overdue within a grace period.

        Raises:
            ObligationError: If the obligation is unknown, neither outstanding nor overdue,
                outstanding at or after its position, or overdue at or before the moment it
                became overdue.
        """
        slot = self._slot(identifier)
        at = _moment(at)
        if slot.status is ObligationStatus.OVERDUE:
            if slot.overdue is None or not at > slot.overdue:
                raise ObligationError(f"{identifier} is overdue; it is void only after that")
        else:
            slot = self._outstanding_before(identifier, at)
        slot.status = ObligationStatus.VOID
        slot.resolved = at

    def _judge(self, identifier: str, at: Moment, status: ObligationStatus) -> None:
        slot = self._slot(identifier)
        at = _moment(at)
        moment = slot.obligation.moment
        if slot.status is ObligationStatus.OVERDUE:
            if status is ObligationStatus.UNPAID:
                since = moment if slot.overdue is None else slot.overdue
                if at < since:
                    raise ObligationError(
                        f"{identifier} is overdue since {since.label()}; it is recorded "
                        f"unpaid at or after that, not at {at.label()}"
                    )
            elif at.position is not moment.position or at.day <= moment.day:
                raise ObligationError(
                    f"{identifier} is overdue; it is judged at {moment.position.name.lower()} "
                    f"on a later day, not at {at.label()}"
                )
            slot.status = status
            slot.resolved = at
            return
        if slot.status is not ObligationStatus.OUTSTANDING:
            raise ObligationError(f"{identifier} is {slot.status}, not outstanding")
        if status is ObligationStatus.UNPAID:
            if at.day != moment.day or at > moment:
                raise ObligationError(
                    f"{identifier} is recorded unpaid on day {moment.day} at or before "
                    f"{moment.label()}, not at {at.label()}"
                )
        elif at != moment:
            raise ObligationError(f"{identifier} is judged at {moment.label()}, not {at.label()}")
        slot.status = status
        slot.resolved = at

    def mark_paid(self, identifier: str, at: Moment) -> None:
        """Record an obligation paid in full at its settlement moment, or an overdue
        obligation cured at its position on a later day.

        Raises:
            ObligationError: If it is unknown, neither outstanding nor overdue, or ``at`` is
                not a moment at which it is judged.
        """
        self._judge(identifier, at, ObligationStatus.PAID)

    def mark_overdue(self, identifier: str, at: Moment) -> None:
        """Record an outstanding obligation not met at its settlement moment as overdue
        within a grace period.

        Raises:
            ObligationError: If it is unknown, not outstanding, or ``at`` is not its moment.
        """
        slot = self._slot(identifier)
        at = _moment(at)
        if slot.status is not ObligationStatus.OUTSTANDING:
            raise ObligationError(f"{identifier} is {slot.status}, not outstanding")
        if at != slot.obligation.moment:
            raise ObligationError(
                f"{identifier} becomes overdue at {slot.obligation.moment.label()}, not "
                f"{at.label()}"
            )
        slot.status = ObligationStatus.OVERDUE
        slot.overdue = at

    def mark_failed(self, identifier: str, at: Moment) -> None:
        """Record an obligation as the liquidity failure at its settlement moment, or an
        overdue obligation not cured by the end of its grace period.

        Raises:
            ObligationError: If it is unknown, neither outstanding nor overdue, ``at`` is
                not a moment at which it is judged, or another obligation has already
                failed.
        """
        if any(slot.status is ObligationStatus.FAILED for slot in self._slots.values()):
            raise ObligationError("a liquidity failure is already recorded in the book")
        self._judge(identifier, at, ObligationStatus.FAILED)

    def mark_unpaid(self, identifier: str, at: Moment) -> None:
        """Record an obligation unpaid because an earlier one failed at its deadline.

        ``at`` is the moment of the failure: on the obligation's due day, at or before its
        settlement position; for an overdue obligation, the moment it became overdue (an
        obligation judged after it at the same deadline failed) or any later moment.

        Raises:
            ObligationError: If it is unknown, neither outstanding nor overdue, or ``at`` is
                not a permitted moment.
        """
        self._judge(identifier, at, ObligationStatus.UNPAID)

    # Queries ------------------------------------------------------------------------

    def _slot(self, identifier: str) -> _Slot:
        try:
            return self._slots[identifier]
        except KeyError:
            raise ObligationError(f"no obligation {identifier!r} in the book") from None

    def __len__(self) -> int:
        return len(self._slots)

    def __contains__(self, identifier: object) -> bool:
        return identifier in self._slots

    def get(self, identifier: str) -> Obligation:
        """Obligation by identifier, as it stands.

        Raises:
            ObligationError: If no obligation has the identifier.
        """
        return self._slot(identifier).obligation

    def status(self, identifier: str) -> ObligationStatus:
        """Status of an obligation.

        Raises:
            ObligationError: If no obligation has the identifier.
        """
        return self._slot(identifier).status

    def record(self, identifier: str) -> ObligationRecord:
        """Record of an obligation.

        Raises:
            ObligationError: If no obligation has the identifier.
        """
        return self._slot(identifier).record()

    def failure_moment(self) -> Moment | None:
        """Moment at which the liquidity failure was determined, the last moment of the path
        at which anything settled; None when no obligation has failed.

        It is the failed obligation's deadline, or, for an obligation that failed at the end
        of a grace period, the same position on the last day of that period.
        """
        for slot in self._slots.values():
            if slot.status is ObligationStatus.FAILED:
                return slot.resolved
        return None

    def _ordered(self, slots: list[_Slot]) -> tuple[Obligation, ...]:
        slots.sort(key=lambda slot: settlement_key(slot.obligation, slot.sequence))
        return tuple(slot.obligation for slot in slots)

    def due(self, day: int, position: EventPosition | None = None) -> tuple[Obligation, ...]:
        """Obligations due on a day, at one position or at every position, in settlement
        order, whatever their status.

        Raises:
            ObligationError: If the day or position is invalid.
        """
        try:
            Moment(day, EventPosition.OPEN if position is None else position)
        except MomentError as error:
            raise ObligationError(str(error)) from error
        return self._ordered(
            [
                slot
                for slot in self._slots.values()
                if slot.obligation.day == day
                and (position is None or slot.obligation.position is position)
            ]
        )

    def outstanding(self, day: int, position: EventPosition) -> tuple[Obligation, ...]:
        """Outstanding obligations due on a day at a position, in settlement order."""
        return tuple(
            obligation
            for obligation in self.due(day, position)
            if self._slots[obligation.identifier].status is ObligationStatus.OUTSTANDING
        )

    def overdue(self, position: EventPosition | None = None) -> tuple[Obligation, ...]:
        """Overdue obligations, at one settlement position or at every position, by due day
        in settlement order."""
        return self._ordered(
            [
                slot
                for slot in self._slots.values()
                if slot.status is ObligationStatus.OVERDUE
                and (position is None or slot.obligation.position is position)
            ]
        )

    def judged_at(self, day: int, position: EventPosition) -> tuple[Obligation, ...]:
        """Obligations judged at a position of a day: the outstanding ones due then and the
        overdue ones of that position due earlier, ordered by ``judgement_key``.

        Without overdue obligations this is ``outstanding(day, position)``.

        Raises:
            ObligationError: If the day or position is invalid.
        """
        try:
            Moment(day, position)
        except MomentError as error:
            raise ObligationError(str(error)) from error
        slots = [
            slot
            for slot in self._slots.values()
            if slot.obligation.position is position
            and (
                (slot.status is ObligationStatus.OUTSTANDING and slot.obligation.day == day)
                or (slot.status is ObligationStatus.OVERDUE and slot.obligation.day < day)
            )
        ]
        slots.sort(key=lambda slot: judgement_key(slot.obligation, slot.sequence))
        return tuple(slot.obligation for slot in slots)

    def notified_on(self, day: int) -> tuple[Obligation, ...]:
        """Obligations notified on a day, in settlement order."""
        return self._ordered([slot for slot in self._slots.values() if slot.notified.day == day])

    def known_outstanding(self) -> tuple[Obligation, ...]:
        """Every outstanding or overdue obligation, by due day in settlement order."""
        return self._ordered(
            [
                slot
                for slot in self._slots.values()
                if slot.status in (ObligationStatus.OUTSTANDING, ObligationStatus.OVERDUE)
            ]
        )

    def records(self) -> tuple[ObligationRecord, ...]:
        """Every record, by due day in settlement order."""
        slots = sorted(
            self._slots.values(), key=lambda slot: settlement_key(slot.obligation, slot.sequence)
        )
        return tuple(slot.record() for slot in slots)

    def export(self) -> list[dict[str, PlainValue]]:
        """Plain-data export of every record, by due day in settlement order."""
        return [record.as_record() for record in self.records()]
