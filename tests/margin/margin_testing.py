"""Shared helpers of the margin tests.

``run_margin`` runs one path with the funding-conditions component first, then the
variation-margin and independent-amount components and any other components given. The
plain and reference settings are those of ``funding_testing``: in the plain setting notes
price at 100 with a zero coupon, rates are zero and the forwards' strike equals the opening
index, so a move of the index by ``x`` changes dealer A's netting set by ``-0.2 x`` and
dealer B's by ``-0.1 x`` (short forwards of 20 and 10 on an index at 100).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

from collections.abc import Sequence

from funding_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    TOLERANCE,
    InjectingComponent,
    RecordingPolicy,
    conditions,
    config_with,
    flat,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    run,
    shifted,
    shocked,
)

from marginbound.config.schema import FundConfig
from marginbound.funding.regimes import FundingConditions
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.state import InstitutionState
from marginbound.margin import IndependentAmountComponent, VariationMarginComponent
from marginbound.market.state import MarketState
from marginbound.simulation import Component, ObligationStatus, PathRecord, Policy

__all__ = [
    "DEALER_A",
    "DEALER_B",
    "LENDER",
    "TOLERANCE",
    "InjectingComponent",
    "RecordingPolicy",
    "balance",
    "conditions",
    "config_with",
    "flat",
    "open_plain_funding",
    "open_reference_funding",
    "plain_config",
    "posted",
    "received",
    "reference_config",
    "run_margin",
    "shifted",
    "shocked",
    "statuses",
    "walk",
]


def balance(state: InstitutionState, kind: AccountType, key: str | None = None) -> float:
    """Ledger balance of an account."""
    return state.ledger.balance(Account(kind, key))


def posted(state: InstitutionState, dealer: str) -> float:
    """``Q_k``."""
    return balance(state, AccountType.VARIATION_MARGIN_POSTED, dealer)


def received(state: InstitutionState, dealer: str) -> float:
    """``R_k``."""
    return balance(state, AccountType.VARIATION_MARGIN_RECEIVED, dealer)


def statuses(record: PathRecord) -> dict[str, ObligationStatus]:
    """Status of every obligation of a path, by identifier."""
    return {item.obligation.identifier: item.status for item in record.obligations}


def walk(opened: OpenedInstitution, factors: Sequence[float]) -> tuple[MarketState, ...]:
    """Flat path whose index at the close of day ``d`` is the opening index times
    ``factors[d - 1]``; later closes keep the last factor."""
    path = list(flat(opened))
    base = path[0].equity_index
    for day in range(1, len(path)):
        factor = factors[min(day, len(factors)) - 1]
        path[day] = dataclasses.replace(path[day], equity_index=base * factor)
    return tuple(path)


def run_margin(
    opened: OpenedInstitution,
    *,
    path: Sequence[MarketState] | None = None,
    funding: FundingConditions | None = None,
    policy: Policy | None = None,
    extra: Sequence[Component] = (),
    before: Sequence[Component] = (),
) -> tuple[PathRecord, VariationMarginComponent, IndependentAmountComponent]:
    """Run a path with the margin components; returns the record and both components.

    ``funding`` defaults to the normal regime for the opened configuration; components in
    ``before`` run ahead of the margin components and those in ``extra`` after them.
    """
    config: FundConfig = opened.state.configuration
    conditions_ = conditions("normal", config) if funding is None else funding
    vm = VariationMarginComponent()
    ia = IndependentAmountComponent(conditions_)
    record = run(
        opened,
        (*before, vm, ia, *extra),
        policy,
        conditions_,
        path=path,
    )
    return record, vm, ia
