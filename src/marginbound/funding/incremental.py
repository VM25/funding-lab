"""Uncommitted incremental borrowing from the repo lender into the repo pool.

Incremental borrowing is overnight borrowing from the repo lender, secured by the repo pool
at the repo haircut of the day and priced at the overnight rate plus the uncommitted spread.

* Request: at the decision position of day ``t``, for at most
  ``kappa_t x max(cap - repo principal, 0)`` less what has already been borrowed at that
  decision, with ``kappa_t`` the availability fraction notified at 10:00, ``cap`` the opening
  repo principal plus the cap headroom and the repo principal that of every tranche and of
  incremental borrowing read from the ledger at the decision (amounts due that day
  included). The standby facility is outside the cap.
* Settlement: the cash arrives at the start of the securities window (6b) against the
  collateral delivered to the repo pool with it.
* Maturity and roll: every borrowing matures the next business day. On day ``t`` the
  interest accrued and ``(1 - kappa_t)`` of the principal are due at the secured-funding
  payments; the rest rolls.
* Repayment: the fund may repay principal that would otherwise roll; it is paid at 6c in the
  settlement order of incremental borrowing.

Interest accrues at the open of each business day on the principal outstanding at the open,
at the overnight rate of the previous close plus the spread, over the calendar days since the
previous business day, at the repo day count. Amounts are USD millions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Final

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import INCREMENTAL, REPO, obligation_identifier
from marginbound.funding.collateral import uncommitted_capacity
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.positions import EventPosition
from marginbound.simulation.obligations import (
    Obligation,
    ObligationForm,
    ObligationKind,
    SettlementLeg,
)

INCREMENTAL_PRINCIPAL: Final = Account(AccountType.INCREMENTAL_BORROWING)
"""Liability account of incremental borrowing."""
INCREMENTAL_ACCRUED: Final = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, INCREMENTAL)
"""Interest accrued and unpaid on incremental borrowing."""


def incremental_principal(balances: Mapping[Account, float]) -> float:
    """Incremental borrowing outstanding, from ledger balances."""
    return balances.get(INCREMENTAL_PRINCIPAL, 0.0)


def incremental_accrued(balances: Mapping[Account, float]) -> float:
    """Interest accrued and unpaid on incremental borrowing, from ledger balances."""
    return balances.get(INCREMENTAL_ACCRUED, 0.0)


def borrowing_capacity(
    availability: float,
    balances: Mapping[Account, float],
    config: FundConfig,
    borrowed_at_decision: float = 0.0,
) -> float:
    """New incremental borrowing still permitted at the decision of a day:
    ``kappa x max(cap - repo principal, 0)`` less the borrowing already accepted at that
    decision, floored at zero.

    Raises:
        CollateralError: If the availability fraction is outside [0, 1].
    """
    capacity = uncommitted_capacity(availability, balances, config)
    return max(capacity - max(borrowed_at_decision, 0.0), 0.0)


def rolled_principal(availability: float, balances: Mapping[Account, float]) -> float:
    """Incremental principal rolled on a day: ``kappa x principal``."""
    return availability * incremental_principal(balances)


def roll_obligation(
    day: int,
    config: FundConfig,
    balances: Mapping[Account, float],
    availability: float,
    *,
    component: str = REPO,
) -> Obligation | None:
    """The amount due on incremental borrowing at the secured-funding payments of a day: the
    interest accrued, then the ``(1 - kappa)`` of principal not rolled; None when nothing is
    due.

    The interest leg is listed before the principal leg, so that proceeds applied to the
    obligation pay interest first.
    """
    interest = incremental_accrued(balances)
    principal = (1.0 - availability) * incremental_principal(balances)
    legs: list[SettlementLeg] = []
    if interest > 0.0:
        legs.append(
            SettlementLeg(EntryCategory.INCREMENTAL_INTEREST_PAID, INCREMENTAL_ACCRUED, interest)
        )
    if principal > 0.0:
        legs.append(
            SettlementLeg(
                EntryCategory.INCREMENTAL_PRINCIPAL_REPAID, INCREMENTAL_PRINCIPAL, principal
            )
        )
    if not legs:
        return None
    return Obligation(
        identifier=obligation_identifier(component, ObligationKind.INCREMENTAL_BORROWING, day),
        day=day,
        kind=ObligationKind.INCREMENTAL_BORROWING,
        counterparty=config.repo.lender_id,
        amount=math.fsum(leg.amount for leg in legs),
        form=ObligationForm.CASH,
        contract=INCREMENTAL,
        settlement=tuple(legs),
    )


def repayment_obligation(
    day: int, config: FundConfig, amount: float, sequence: int, *, component: str = REPO
) -> Obligation:
    """A voluntary repayment of incremental principal that would otherwise roll, due at the
    secured-funding payments of the day."""
    return Obligation(
        identifier=obligation_identifier(
            component, ObligationKind.INCREMENTAL_BORROWING, day, "repay", str(sequence)
        ),
        day=day,
        kind=ObligationKind.INCREMENTAL_BORROWING,
        counterparty=config.repo.lender_id,
        amount=amount,
        form=ObligationForm.CASH,
        contract=INCREMENTAL,
        settlement=(
            SettlementLeg(
                EntryCategory.INCREMENTAL_PRINCIPAL_REPAID, INCREMENTAL_PRINCIPAL, amount
            ),
        ),
    )


def borrowing_entry(day: int, amount: float) -> Entry:
    """Cash received from incremental borrowing at the draws of the securities window."""
    return Entry(
        day=day,
        position=EventPosition.DRAWS,
        category=EntryCategory.INCREMENTAL_BORROWING,
        debit=FREE_CASH,
        credit=INCREMENTAL_PRINCIPAL,
        amount=amount,
        contract=INCREMENTAL,
        memo="incremental borrowing settled",
    )
