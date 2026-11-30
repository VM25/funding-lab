"""Event positions and the chart of accounts."""

from __future__ import annotations

import pytest

from marginbound.institution.accounts import (
    PNL_TYPES,
    Account,
    AccountClass,
    AccountError,
    AccountType,
    AttributionCategory,
    KeyKind,
    NormalSide,
    account_types,
    pnl_account,
)
from marginbound.institution.positions import EventPosition, Moment, order_key, strictly_before


def test_positions_follow_the_timed_event_order() -> None:
    steps = [position.step for position in sorted(EventPosition)]
    assert steps == [
        "1", "2", "3", "4", "5", "6a", "6a'", "6b", "6c", "6d", "6e", "7", "8", "9", "10", "11",
    ]  # fmt: skip
    assert EventPosition.DECISION < EventPosition.SECURITIES_INFLOWS < EventPosition.UNWINDS
    assert EventPosition.SECURITIES_DEADLINE < EventPosition.CLOSE < EventPosition.CASH_DEADLINE
    assert EventPosition.CASH_DEADLINE.clock == "18:45"
    assert EventPosition.DRAWS.clock is None


def test_moments_order_by_day_then_position() -> None:
    late = Moment(3, EventPosition.RECONCILIATION)
    early = Moment(4, EventPosition.OPEN)
    assert late < early
    assert order_key(3, EventPosition.RECONCILIATION) < order_key(4, EventPosition.OPEN)
    assert strictly_before(Moment(4, EventPosition.SECURITIES_INFLOWS), Moment(4, EventPosition(9)))
    same = Moment(4, EventPosition.CASH_DEADLINE)
    assert not strictly_before(same, same)
    assert sorted([early, late]) == [late, early]
    assert late.label() == "day 3, step 11"


@pytest.mark.parametrize("day", [-1, True, 1.0])
def test_moment_rejects_invalid_day(day: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        Moment(day, EventPosition.OPEN)  # type: ignore[arg-type]


def test_every_account_type_has_a_class_and_key_kind() -> None:
    for kind in AccountType:
        assert isinstance(kind.account_class, AccountClass)
        assert isinstance(kind.key_kind, KeyKind)
    assert account_types(AccountClass.CONTRA_ASSET) == (AccountType.LOSS_ALLOWANCE,)
    assert len(account_types(AccountClass.ASSET)) == 13
    assert len(account_types(AccountClass.LIABILITY)) == 9
    assert len(account_types(AccountClass.EQUITY)) == 9
    assert AccountType.FREE_CASH.normal_side is NormalSide.DEBIT
    assert AccountType.LOSS_ALLOWANCE.normal_side is NormalSide.CREDIT
    assert AccountType.REPO_PRINCIPAL.normal_side is NormalSide.CREDIT


def test_one_pnl_account_per_attribution_category() -> None:
    assert set(PNL_TYPES) == set(AttributionCategory)
    for category in AttributionCategory:
        account = pnl_account(category)
        assert account.kind.attribution is category
        assert account.account_class is AccountClass.EQUITY


def test_account_keys_are_validated() -> None:
    assert Account(AccountType.SECURITIES, "T5").label() == "securities[T5]"
    with pytest.raises(AccountError):
        Account(AccountType.SECURITIES)
    with pytest.raises(AccountError):
        Account(AccountType.FREE_CASH, "x")
    with pytest.raises(AccountError):
        Account(AccountType.REPO_PRINCIPAL, " ")
