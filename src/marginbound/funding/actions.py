"""Action vocabulary of the funding and margin contracts, and the names they share.

Every action a policy may propose is a frozen value with the exact fields its handler
needs. Amounts are USD millions; quantities are line units (face in USD millions for a
note, index units for the equity line). Each action kind is executed by the handler of
exactly one component, named in ``ACTION_COMPONENTS``.

========================  ===========================  =====================================
Kind                      Type                         Meaning
========================  ===========================  =====================================
``borrow``                ``Borrow``                   Uncommitted incremental borrowing;
                                                       cash and collateral settle at 6b.
``repay``                 ``Repay``                    Repayment of the overnight tranche or
                                                       of incremental borrowing at 6c, with
                                                       release of the excess it creates.
``draw_standby``          ``DrawStandby``              Standby draw; cash and collateral
                                                       settle at 6b.
``repay_standby``         ``RepayStandby``             Standby repayment at 6c, with
                                                       release of the excess it creates.
``pledge_repo``           ``PledgeRepo``               Free securities to the repo pool.
``pledge_standby``        ``PledgeStandby``            Free securities to the standby pool.
``pledge_independent_     ``PledgeIndependentAmount``  Free securities to the custodian of a
amount``                                               dealer.
``release_repo``          ``ReleaseRepo``              Excess securities or cash margin
                                                       released by the repo lender.
``release_standby``       ``ReleaseStandby``           The same for the standby pool.
``release_independent_    ``ReleaseIndependentAmount`` Excess independent amount released.
amount``
``substitute``            ``Substitute``               Free securities into the repo pool
                                                       against pooled securities out.
``sell``                  ``Sell``                     Sale of a free quantity, T+1.
``unwind``                ``Unwind``                   Sale of a pooled repo quantity, T+1.
========================  ===========================  =====================================

A pledge to a location at which a coverage deficit is called that day is the election of
the coverage-deficit rule: the pledged securities are the securities part of the deficit,
delivered at 6d (repo and standby pools) or 6e (independent amount). A pledge to a location
with no deficit called that day is delivered at 6b.

``resource_claim`` states the free cash and the unflagged quantities at each location an
action uses at the decision position, so that its handler and any policy-side validator
claim the same resources.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Final

from marginbound.institution.inventory import (
    FREE,
    REPO_POOL,
    STANDBY_POOL,
    Location,
    LocationKind,
    custodian,
)
from marginbound.simulation.errors import ActionError
from marginbound.simulation.obligations import ObligationKind
from marginbound.simulation.plain import PlainValue
from marginbound.simulation.policy import Action, ResourceClaim

# Names shared by the components --------------------------------------------------------

FUNDING_CONDITIONS: Final = "funding_conditions"
"""Component giving the notices of the funding conditions and their terms in force."""
REPO: Final = "repo"
"""Component of the repo tranches, the repo pool, cash margin and incremental borrowing."""
STANDBY: Final = "standby"
"""Component of the committed standby facility and its pool."""
SALES: Final = "sales"
"""Component of sales, reservations, settlement and unwinds."""
VARIATION_MARGIN: Final = "variation_margin"
"""Component of variation margin and collateral interest."""
INDEPENDENT_AMOUNT: Final = "independent_amount"
"""Component of the independent amount, fund failure, grace and termination terms."""
COMPONENT_NAMES: Final = (
    FUNDING_CONDITIONS,
    VARIATION_MARGIN,
    INDEPENDENT_AMOUNT,
    STANDBY,
    REPO,
    SALES,
)
"""Every shared component name, in the order of the standard component list: the funding
notices first; variation margin before the independent amount, so that a close-out amount
fixed among the cash receipts of its day reads the margin balances after that day's
variation margin received; the standby facility before repo, so that the standby amounts
due today are in the obligation book when the repo coverage test applies unwind proceeds to
every amount due to the lender."""

INCREMENTAL: Final = "incremental"
"""Contract key of incremental borrowing: its accrued interest payable account."""
STANDBY_INTEREST_CONTRACT: Final = "standby"
"""Contract key of interest accrued on standby draws."""
COMMITMENT_FEE_CONTRACT: Final = "standby_commitment_fee"
"""Contract key of the standby commitment fee accrued."""
REPO_CASH_MARGIN_CONTRACT: Final = "repo_cash_margin"
"""Contract key of interest receivable on cash margin held by the repo lender."""
STANDBY_CASH_MARGIN_CONTRACT: Final = "standby_cash_margin"
"""Contract key of interest receivable on cash margin held by the standby lender."""


def variation_margin_contract(dealer: str) -> str:
    """Contract key of collateral interest on variation margin with a dealer."""
    return f"variation_margin.{_text(dealer, 'dealer')}"


def independent_amount_contract(dealer: str) -> str:
    """Contract key of interest on cash posted as independent amount for a dealer."""
    return f"independent_amount.{_text(dealer, 'dealer')}"


RESERVED_CONTRACT_KEYS: Final = frozenset(
    {
        INCREMENTAL,
        STANDBY_INTEREST_CONTRACT,
        COMMITMENT_FEE_CONTRACT,
        REPO_CASH_MARGIN_CONTRACT,
        STANDBY_CASH_MARGIN_CONTRACT,
    }
)
"""Contract keys no repo tranche identifier may take."""


def check_contract_keys(tranche_ids: Iterable[str]) -> None:
    """Refuse repo tranche identifiers that collide with a shared contract key.

    Raises:
        ActionError: If a tranche identifier is a reserved key or names a dealer contract.
    """
    for tranche in tranche_ids:
        prefix = tranche.split(".", 1)[0]
        if tranche in RESERVED_CONTRACT_KEYS or prefix in (VARIATION_MARGIN, INDEPENDENT_AMOUNT):
            raise ActionError(f"repo tranche {tranche!r} collides with a shared contract key")


def obligation_identifier(component: str, kind: ObligationKind, day: int, *parts: str) -> str:
    """Identifier of an obligation, unique on a path when ``parts`` distinguish the
    obligations of one component, class and day: ``component.kind.dDAY[.part...]``."""
    if isinstance(day, bool) or not isinstance(day, int) or day < 1:
        raise ActionError(f"an obligation is due on a day of at least 1, not {day!r}")
    if not isinstance(kind, ObligationKind):
        raise ActionError(f"kind must be an ObligationKind, got {kind!r}")
    tail = "".join(f".{_text(part, 'identifier part')}" for part in parts)
    return f"{_text(component, 'component')}.{kind}.d{day}{tail}"


# Action kinds ---------------------------------------------------------------------------

BORROW: Final = "borrow"
REPAY: Final = "repay"
DRAW_STANDBY: Final = "draw_standby"
REPAY_STANDBY: Final = "repay_standby"
PLEDGE_REPO: Final = "pledge_repo"
PLEDGE_STANDBY: Final = "pledge_standby"
PLEDGE_INDEPENDENT_AMOUNT: Final = "pledge_independent_amount"
RELEASE_REPO: Final = "release_repo"
RELEASE_STANDBY: Final = "release_standby"
RELEASE_INDEPENDENT_AMOUNT: Final = "release_independent_amount"
SUBSTITUTE: Final = "substitute"
SELL: Final = "sell"
UNWIND: Final = "unwind"

ACTION_COMPONENTS: Final[Mapping[str, str]] = {
    BORROW: REPO,
    REPAY: REPO,
    PLEDGE_REPO: REPO,
    RELEASE_REPO: REPO,
    SUBSTITUTE: REPO,
    DRAW_STANDBY: STANDBY,
    REPAY_STANDBY: STANDBY,
    PLEDGE_STANDBY: STANDBY,
    RELEASE_STANDBY: STANDBY,
    SELL: SALES,
    UNWIND: SALES,
    PLEDGE_INDEPENDENT_AMOUNT: INDEPENDENT_AMOUNT,
    RELEASE_INDEPENDENT_AMOUNT: INDEPENDENT_AMOUNT,
}
"""Component whose handler executes each action kind."""


# Field checks ---------------------------------------------------------------------------


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ActionError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ActionError(f"{name} must be a number, got {value!r}")
    if not (math.isfinite(value) and value > 0.0):
        raise ActionError(f"{name} must be finite and strictly positive, got {value}")
    return float(value)


def _non_negative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ActionError(f"{name} must be a number, got {value!r}")
    if not (math.isfinite(value) and value >= 0.0):
        raise ActionError(f"{name} must be finite and non-negative, got {value}")
    return float(value)


@dataclass(frozen=True, slots=True)
class SecurityQuantity:
    """A quantity of one security line.

    Attributes:
        line: Security line.
        quantity: Quantity, line units, finite and strictly positive.

    Raises:
        ActionError: If the line is empty or the quantity is not finite and positive.
    """

    line: str
    quantity: float

    def __post_init__(self) -> None:
        _text(self.line, "line")
        object.__setattr__(self, "quantity", _positive(self.quantity, "quantity"))


def _securities(action: Action, name: str, *, required: bool) -> tuple[SecurityQuantity, ...]:
    raw = getattr(action, name)
    if isinstance(raw, str | bytes) or not isinstance(raw, Iterable):
        raise ActionError(f"{name} must be a sequence of SecurityQuantity")
    items = tuple(raw)
    if not all(isinstance(item, SecurityQuantity) for item in items):
        raise ActionError(f"{name} must hold SecurityQuantity values")
    lines = [item.line for item in items]
    if len(lines) != len(set(lines)):
        raise ActionError(f"{name} names a line more than once")
    if required and not items:
        raise ActionError(f"{name} names at least one security")
    object.__setattr__(action, name, items)
    return items


# Actions --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Borrow(Action):
    """Uncommitted incremental borrowing from the repo lender, into the repo pool.

    Requested at the decision position; the cash and the collateral settle at 6b. The
    amount is at most the availability fraction of the day times the headroom under the
    lender cap; the repo pool, with ``collateral`` delivered, must cover the secured
    amount with the new borrowing at the repo haircut of the day.

    Attributes:
        amount: Principal borrowed, USD millions.
        collateral: Free Treasuries delivered to the repo pool with the borrowing.
    """

    kind: ClassVar[str] = BORROW
    amount: float
    collateral: tuple[SecurityQuantity, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", _positive(self.amount, "amount"))
        _securities(self, "collateral", required=False)


@dataclass(frozen=True, slots=True)
class Repay(Action):
    """Repayment of the overnight tranche or of incremental borrowing beyond the amount
    due, paid at 6c in the settlement order of its class.

    Attributes:
        facility: The uncommitted repo tranche identifier, or ``INCREMENTAL``.
        amount: Principal repaid, USD millions.
        release: Pooled securities whose release the repayment creates, free from the
            next business day.
        release_cash: Cash margin released with the repayment, paid at 6a of the next
            business day.
    """

    kind: ClassVar[str] = REPAY
    facility: str
    amount: float
    release: tuple[SecurityQuantity, ...] = ()
    release_cash: float = 0.0

    def __post_init__(self) -> None:
        _text(self.facility, "facility")
        object.__setattr__(self, "amount", _positive(self.amount, "amount"))
        _securities(self, "release", required=False)
        object.__setattr__(self, "release_cash", _non_negative(self.release_cash, "cash"))


@dataclass(frozen=True, slots=True)
class DrawStandby(Action):
    """Draw on the committed standby facility, into the standby pool.

    Requested at the decision position; the cash and the collateral settle at 6b.

    Attributes:
        amount: Amount drawn, USD millions.
        collateral: Free Treasuries or equity delivered to the standby pool with the draw.
    """

    kind: ClassVar[str] = DRAW_STANDBY
    amount: float
    collateral: tuple[SecurityQuantity, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", _positive(self.amount, "amount"))
        _securities(self, "collateral", required=False)


@dataclass(frozen=True, slots=True)
class RepayStandby(Action):
    """Repayment of standby principal that would otherwise roll, paid at 6c.

    Attributes:
        amount: Principal repaid, USD millions.
        release: Standby-pool securities whose release the repayment creates.
        release_cash: Standby cash margin released with the repayment.
    """

    kind: ClassVar[str] = REPAY_STANDBY
    amount: float
    release: tuple[SecurityQuantity, ...] = ()
    release_cash: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", _positive(self.amount, "amount"))
        _securities(self, "release", required=False)
        object.__setattr__(self, "release_cash", _non_negative(self.release_cash, "cash"))


@dataclass(frozen=True, slots=True)
class PledgeRepo(Action):
    """Free Treasuries pledged to the repo pool.

    Attributes:
        securities: Free quantities pledged.
    """

    kind: ClassVar[str] = PLEDGE_REPO
    securities: tuple[SecurityQuantity, ...]

    def __post_init__(self) -> None:
        _securities(self, "securities", required=True)


@dataclass(frozen=True, slots=True)
class PledgeStandby(Action):
    """Free Treasuries or equity pledged to the standby pool.

    Attributes:
        securities: Free quantities pledged.
    """

    kind: ClassVar[str] = PLEDGE_STANDBY
    securities: tuple[SecurityQuantity, ...]

    def __post_init__(self) -> None:
        _securities(self, "securities", required=True)


@dataclass(frozen=True, slots=True)
class PledgeIndependentAmount(Action):
    """Free Treasuries posted as independent amount at the custodian of a dealer.

    Attributes:
        dealer: Dealer whose requirement the securities secure.
        securities: Free quantities posted.
    """

    kind: ClassVar[str] = PLEDGE_INDEPENDENT_AMOUNT
    dealer: str
    securities: tuple[SecurityQuantity, ...]

    def __post_init__(self) -> None:
        _text(self.dealer, "dealer")
        _securities(self, "securities", required=True)


def _release_fields(action: ReleaseRepo | ReleaseStandby | ReleaseIndependentAmount) -> None:
    items = _securities(action, "securities", required=False)
    cash = _non_negative(action.cash, "cash")
    object.__setattr__(action, "cash", cash)
    if not items and cash == 0.0:
        raise ActionError("a release names securities or cash")


@dataclass(frozen=True, slots=True)
class ReleaseRepo(Action):
    """Release of excess repo collateral, requested at the decision position.

    Securities leave the pool at the securities deadline and are free from the next
    business day; cash margin is paid at 6a of the next business day.

    Attributes:
        securities: Unflagged pooled quantities released.
        cash: Cash margin released, USD millions.
    """

    kind: ClassVar[str] = RELEASE_REPO
    securities: tuple[SecurityQuantity, ...] = ()
    cash: float = 0.0

    def __post_init__(self) -> None:
        _release_fields(self)


@dataclass(frozen=True, slots=True)
class ReleaseStandby(Action):
    """Release of excess standby collateral, as for the repo pool.

    Attributes:
        securities: Pooled quantities released.
        cash: Standby cash margin released, USD millions.
    """

    kind: ClassVar[str] = RELEASE_STANDBY
    securities: tuple[SecurityQuantity, ...] = ()
    cash: float = 0.0

    def __post_init__(self) -> None:
        _release_fields(self)


@dataclass(frozen=True, slots=True)
class ReleaseIndependentAmount(Action):
    """Release of excess independent amount posted for a dealer.

    Attributes:
        dealer: Dealer of the custodian.
        securities: Quantities at the custodian released.
        cash: Cash independent amount released, USD millions.
    """

    kind: ClassVar[str] = RELEASE_INDEPENDENT_AMOUNT
    dealer: str
    securities: tuple[SecurityQuantity, ...] = ()
    cash: float = 0.0

    def __post_init__(self) -> None:
        _text(self.dealer, "dealer")
        _release_fields(self)


@dataclass(frozen=True, slots=True)
class Substitute(Action):
    """Substitution of repo collateral.

    The new securities are delivered in the securities window; the old ones leave the
    pool at the securities deadline and are free from the next business day.

    Attributes:
        deliver: Free quantities delivered to the repo pool.
        release: Unflagged pooled quantities released.
    """

    kind: ClassVar[str] = SUBSTITUTE
    deliver: tuple[SecurityQuantity, ...]
    release: tuple[SecurityQuantity, ...]

    def __post_init__(self) -> None:
        _securities(self, "deliver", required=True)
        _securities(self, "release", required=True)


@dataclass(frozen=True, slots=True)
class Sell(Action):
    """Sale of a free quantity, executed at today's close and settled T+1.

    Attributes:
        line: Security line.
        quantity: Quantity sold, line units.
    """

    kind: ClassVar[str] = SELL
    line: str
    quantity: float

    def __post_init__(self) -> None:
        _text(self.line, "line")
        object.__setattr__(self, "quantity", _positive(self.quantity, "quantity"))


@dataclass(frozen=True, slots=True)
class Unwind(Action):
    """Sale of a quantity pledged in the repo pool, executed at today's close and settled
    T+1 against the amounts due to the lender.

    Attributes:
        line: Security line.
        quantity: Pooled quantity sold, line units.
    """

    kind: ClassVar[str] = UNWIND
    line: str
    quantity: float

    def __post_init__(self) -> None:
        _text(self.line, "line")
        object.__setattr__(self, "quantity", _positive(self.quantity, "quantity"))


type FundingAction = (
    Borrow
    | Repay
    | DrawStandby
    | RepayStandby
    | PledgeRepo
    | PledgeStandby
    | PledgeIndependentAmount
    | ReleaseRepo
    | ReleaseStandby
    | ReleaseIndependentAmount
    | Substitute
    | Sell
    | Unwind
)
"""Every action of the vocabulary."""

ACTION_TYPES: Final[Mapping[str, type[Action]]] = {
    cls.kind: cls
    for cls in (
        Borrow,
        Repay,
        DrawStandby,
        RepayStandby,
        PledgeRepo,
        PledgeStandby,
        PledgeIndependentAmount,
        ReleaseRepo,
        ReleaseStandby,
        ReleaseIndependentAmount,
        Substitute,
        Sell,
        Unwind,
    )
}
"""Action type of each kind."""
ACTION_KINDS: Final = tuple(ACTION_TYPES)
"""Every action kind, in the order of the vocabulary."""


# Constructors ---------------------------------------------------------------------------


def _quantities(
    items: Iterable[SecurityQuantity | tuple[str, float]],
) -> tuple[SecurityQuantity, ...]:
    result: list[SecurityQuantity] = []
    for item in items:
        if isinstance(item, SecurityQuantity):
            result.append(item)
        elif isinstance(item, tuple) and len(item) == 2:
            result.append(SecurityQuantity(item[0], item[1]))
        else:
            raise ActionError(f"expected a SecurityQuantity or (line, quantity), got {item!r}")
    return tuple(result)


type Quantities = Iterable[SecurityQuantity | tuple[str, float]]
"""Security quantities as values or ``(line, quantity)`` pairs."""


def borrow(amount: float, collateral: Quantities = ()) -> Borrow:
    """Incremental borrowing with the free Treasuries delivered as its collateral."""
    return Borrow(amount, _quantities(collateral))


def repay(
    facility: str, amount: float, release: Quantities = (), release_cash: float = 0.0
) -> Repay:
    """Repayment of the overnight tranche or of incremental borrowing."""
    return Repay(facility, amount, _quantities(release), release_cash)


def draw_standby(amount: float, collateral: Quantities = ()) -> DrawStandby:
    """Standby draw with the free securities delivered as its collateral."""
    return DrawStandby(amount, _quantities(collateral))


def repay_standby(
    amount: float, release: Quantities = (), release_cash: float = 0.0
) -> RepayStandby:
    """Standby repayment."""
    return RepayStandby(amount, _quantities(release), release_cash)


def pledge(
    destination: Location, securities: Quantities
) -> PledgeRepo | PledgeStandby | PledgeIndependentAmount:
    """Pledge of free securities to the repo pool, the standby pool or a custodian.

    Raises:
        ActionError: If the destination is not one of these.
    """
    items = _quantities(securities)
    if destination == REPO_POOL:
        return PledgeRepo(items)
    if destination == STANDBY_POOL:
        return PledgeStandby(items)
    if isinstance(destination, Location) and destination.kind is LocationKind.CUSTODIAN:
        assert destination.dealer is not None
        return PledgeIndependentAmount(destination.dealer, items)
    raise ActionError(f"securities are pledged to a pool or a custodian, not {destination!r}")


def release(
    location: Location, securities: Quantities = (), cash: float = 0.0
) -> ReleaseRepo | ReleaseStandby | ReleaseIndependentAmount:
    """Release of excess collateral from the repo pool, the standby pool or a custodian.

    Raises:
        ActionError: If the location is not one of these.
    """
    items = _quantities(securities)
    if location == REPO_POOL:
        return ReleaseRepo(items, cash)
    if location == STANDBY_POOL:
        return ReleaseStandby(items, cash)
    if isinstance(location, Location) and location.kind is LocationKind.CUSTODIAN:
        assert location.dealer is not None
        return ReleaseIndependentAmount(location.dealer, items, cash)
    raise ActionError(f"collateral is released from a pool or a custodian, not {location!r}")


def substitute(deliver: Quantities, release_: Quantities) -> Substitute:
    """Substitution of repo collateral: ``deliver`` in, ``release_`` out."""
    return Substitute(_quantities(deliver), _quantities(release_))


def sell(line: str, quantity: float, source: Location = FREE) -> Sell | Unwind:
    """Sale of a free quantity, or unwind of a quantity in the repo pool.

    Raises:
        ActionError: If the source is neither free nor the repo pool.
    """
    if source == FREE:
        return Sell(line, quantity)
    if source == REPO_POOL:
        return Unwind(line, quantity)
    raise ActionError(f"a sale is of a free or repo-pooled quantity, not {source!r}")


# Locations and claims -------------------------------------------------------------------


def location_of(action: Action) -> Location:
    """Collateral location an action acts on.

    Pledges and releases: their pool or custodian. Borrowing, repayment and substitution:
    the repo pool. Standby draws and repayments: the standby pool. Sales: free. Unwinds:
    the repo pool.

    Raises:
        ActionError: If the action is not of the vocabulary.
    """
    match action:
        case Borrow() | Repay() | PledgeRepo() | ReleaseRepo() | Substitute() | Unwind():
            return REPO_POOL
        case DrawStandby() | RepayStandby() | PledgeStandby() | ReleaseStandby():
            return STANDBY_POOL
        case PledgeIndependentAmount() | ReleaseIndependentAmount():
            return custodian(action.dealer)
        case Sell():
            return FREE
    raise ActionError(f"{type(action).__name__} is not an action of the funding vocabulary")


def _held(
    location: Location, items: Sequence[SecurityQuantity]
) -> list[tuple[str, Location, float]]:
    return [(item.line, location, item.quantity) for item in items]


def resource_claim(action: Action) -> ResourceClaim:
    """Free cash and unflagged quantities an action uses at the decision position.

    * borrowing and standby draws: their collateral from free inventory;
    * repayments: the principal in free cash and the released quantities from the pool;
    * pledges: the pledged quantities from free inventory;
    * releases: the released quantities from their location;
    * substitution: the delivered quantities from free, the released ones from the pool;
    * sales: the quantity from free inventory; unwinds: from the repo pool.

    Cash collateral released is not free cash and claims none.

    Raises:
        ActionError: If the action is not of the vocabulary.
    """
    match action:
        case Borrow() | DrawStandby():
            return ResourceClaim(securities=tuple(_held(FREE, action.collateral)))
        case Repay():
            return ResourceClaim(action.amount, tuple(_held(REPO_POOL, action.release)))
        case RepayStandby():
            return ResourceClaim(action.amount, tuple(_held(STANDBY_POOL, action.release)))
        case PledgeRepo() | PledgeStandby() | PledgeIndependentAmount():
            return ResourceClaim(securities=tuple(_held(FREE, action.securities)))
        case ReleaseRepo() | ReleaseStandby() | ReleaseIndependentAmount():
            return ResourceClaim(securities=tuple(_held(location_of(action), action.securities)))
        case Substitute():
            return ResourceClaim(
                securities=(*_held(FREE, action.deliver), *_held(REPO_POOL, action.release))
            )
        case Sell():
            return ResourceClaim(securities=((action.line, FREE, action.quantity),))
        case Unwind():
            return ResourceClaim(securities=((action.line, REPO_POOL, action.quantity),))
    raise ActionError(f"{type(action).__name__} is not an action of the funding vocabulary")


# Parsers --------------------------------------------------------------------------------


def _record_quantities(value: PlainValue, name: str) -> tuple[SecurityQuantity, ...]:
    if not isinstance(value, list):
        raise ActionError(f"{name} must be a list of securities")
    items: list[SecurityQuantity] = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"line", "quantity"}:
            raise ActionError(f"{name} holds {{line, quantity}} records, got {item!r}")
        line, quantity = item["line"], item["quantity"]
        if (
            not isinstance(line, str)
            or isinstance(quantity, bool)
            or not isinstance(quantity, int | float)
        ):
            raise ActionError(f"invalid security record {item!r}")
        items.append(SecurityQuantity(line, float(quantity)))
    return tuple(items)


def parse_action(record: Mapping[str, PlainValue]) -> Action:
    """Typed action of a plain record, the inverse of ``Action.as_record``.

    Raises:
        ActionError: If the kind is unknown, a field is missing, unexpected or invalid.
    """
    kind = record.get("kind")
    if not isinstance(kind, str) or kind not in ACTION_TYPES:
        raise ActionError(f"unknown action kind {kind!r}")
    cls = ACTION_TYPES[kind]
    names = {field.name for field in dataclasses.fields(cls)}
    given = set(record) - {"kind"}
    if given - names:
        raise ActionError(f"{kind} has no field {sorted(given - names)}")
    values: dict[str, object] = {}
    for field in dataclasses.fields(cls):
        if field.name not in record:
            continue
        value = record[field.name]
        if field.name in ("collateral", "release", "securities", "deliver"):
            values[field.name] = _record_quantities(value, field.name)
        else:
            values[field.name] = value
    try:
        return cls(**values)
    except TypeError as error:
        raise ActionError(f"{kind}: {error}") from error


def as_action[T: Action](action: Action, cls: type[T]) -> T:
    """``action`` as an instance of ``cls``.

    Raises:
        ActionError: If it is of another type.
    """
    if not isinstance(action, cls):
        raise ActionError(f"expected a {cls.__name__}, got {type(action).__name__}")
    return action
