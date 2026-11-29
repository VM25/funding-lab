"""Scaling property: multiplying every amount by a positive constant scales every balance
and leaves the status of every posting and every invariant unchanged.

Scaling by a power of two is exact in binary floating point, so the comparison is exact.
For other constants balances are compared to a relative tolerance on sequences whose
statuses do not sit on a floating-point boundary.
"""

from __future__ import annotations

import contextlib
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from institution_testing import DEALER_A, DEALER_B, LINES, opening_entries

from marginbound.institution.accounts import (
    FREE_CASH,
    Account,
    AccountType,
    AttributionCategory,
    pnl_account,
)
from marginbound.institution.ledger import Entry, EntryCategory, Ledger, LedgerError
from marginbound.institution.positions import EventPosition, Moment
from marginbound.institution.postings import (
    coupon_received,
    revalue_netting_set,
    revalue_security,
)

CLOSE = EventPosition.CLOSE
DEADLINE = EventPosition.CASH_DEADLINE


def _magnitudes(low: float, high: float) -> st.SearchStrategy[float]:
    """Zero or a value in ``[low, high]``; no subnormal products under scaling."""
    return st.one_of(st.just(0.0), st.floats(min_value=low, max_value=high))


def _signed(bound: float) -> st.SearchStrategy[float]:
    """Zero or a value with magnitude in ``[1e-6, bound]`` of either sign."""
    magnitude = st.floats(min_value=1e-6, max_value=bound)
    return st.one_of(st.just(0.0), magnitude, magnitude.map(lambda value: -value))


def _cash_entry(
    day: int, category: EntryCategory, debit: Account, credit: Account, amount: float
) -> tuple[Entry, ...]:
    if amount <= 0.0:
        return ()
    return (Entry(day, DEADLINE, category, debit, credit, amount),)


def _candidates(ledger: Ledger, data: st.DataObject, day: int) -> tuple[Entry, ...]:
    """Draw one candidate batch for ``day``: valid for the ledger, or an overdraft."""
    dealer = data.draw(st.sampled_from((DEALER_A, DEALER_B)))
    line = data.draw(st.sampled_from(LINES))
    fraction = data.draw(_magnitudes(1e-6, 1.0))
    cash = ledger.balance(FREE_CASH)
    posted = Account(AccountType.VARIATION_MARGIN_POSTED, dealer)
    kind = data.draw(st.integers(min_value=0, max_value=5))
    if kind == 0:
        category = EntryCategory.VARIATION_MARGIN_POSTED
        return _cash_entry(day, category, posted, FREE_CASH, fraction * cash)
    if kind == 1:
        category = EntryCategory.VARIATION_MARGIN_RETURNED_TO_FUND
        return _cash_entry(day, category, FREE_CASH, posted, fraction * ledger.balance(posted))
    if kind == 2:
        receivable = ledger.balance(Account(AccountType.DERIVATIVE_RECEIVABLE, dealer))
        payable = ledger.balance(Account(AccountType.DERIVATIVE_PAYABLE, dealer))
        value = data.draw(_signed(10.0))
        return revalue_netting_set(day, CLOSE, dealer, receivable - payable, value)
    if kind == 3:
        balance = ledger.balance(Account(AccountType.SECURITIES, line))
        clean = data.draw(_signed(0.5)) * balance
        accrued = data.draw(_magnitudes(1e-6, 0.01)) * balance
        return revalue_security(day, CLOSE, line, clean, accrued)
    if kind == 4:
        amount = fraction * 0.05 * ledger.balance(Account(AccountType.SECURITIES, line))
        if amount <= 0.0:
            return ()
        accrual = Entry(
            day,
            EventPosition.OPEN,
            EntryCategory.ACCRUAL,
            pnl_account(AttributionCategory.FUNDING_COST),
            Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "term_1"),
            amount,
        )
        return (accrual, *coupon_received(day, EventPosition.SECURITIES_INFLOWS, line, amount))
    excess = data.draw(st.floats(min_value=1e-6, max_value=5.0))
    category = EntryCategory.VARIATION_MARGIN_POSTED
    return _cash_entry(day, category, posted, FREE_CASH, cash + excess)


def _history(data: st.DataObject) -> list[tuple[Entry, ...]]:
    ledger = Ledger()
    ledger.post_all(opening_entries())
    batches: list[tuple[Entry, ...]] = []
    for day in range(1, data.draw(st.integers(min_value=1, max_value=25)) + 1):
        batch = _candidates(ledger, data, day)
        if not batch:
            continue
        batches.append(batch)
        with contextlib.suppress(LedgerError):
            ledger.post_all(batch)
    return batches


def _replay(batches: list[tuple[Entry, ...]], factor: float) -> tuple[Ledger, list[bool]]:
    ledger = Ledger()
    ledger.post_all(entry.scaled(factor) for entry in opening_entries())
    statuses: list[bool] = []
    for batch in batches:
        try:
            ledger.post_all(entry.scaled(factor) for entry in batch)
        except LedgerError:
            statuses.append(False)
        else:
            statuses.append(True)
    return ledger, statuses


def _invariant_statuses(ledger: Ledger) -> tuple[bool, ...]:
    return (
        ledger.reconcile().within_tolerance,
        ledger.cash_identity().within_tolerance,
        ledger.cash_identity(Moment(5, EventPosition.OPEN)).within_tolerance,
        ledger.negative_balances() == (),
    )


@settings(max_examples=80, deadline=None)
@given(data=st.data(), power=st.integers(min_value=-8, max_value=8))
def test_power_of_two_scaling_is_exact(data: st.DataObject, power: int) -> None:
    batches = _history(data)
    factor = math.ldexp(1.0, power)
    base, base_statuses = _replay(batches, 1.0)
    scaled, scaled_statuses = _replay(batches, factor)
    assert scaled_statuses == base_statuses
    assert set(scaled.balances()) == set(base.balances())
    for account, balance in base.balances().items():
        assert scaled.balance(account) == balance * factor
    assert scaled.nav() == base.nav() * factor
    assert _invariant_statuses(scaled) == _invariant_statuses(base)
    assert all(_invariant_statuses(base))
    for day in range(1, 26):
        base_day = base.attribution(day)
        assert {c: v * factor for c, v in base_day.items()} == dict(scaled.attribution(day))


@settings(max_examples=80, deadline=None)
@given(factor=st.floats(min_value=0.01, max_value=100.0), fraction=st.floats(0.05, 0.95))
def test_positive_scaling_of_reference_sequence(factor: float, fraction: float) -> None:
    """Margin posted 3, received 1, derivative 0 -> +2 -> -1.5, coupon 0.725, a fraction of
    cash posted, then an overdraft of 0.5: every balance scales by ``factor`` and the
    statuses are (accepted x 5, rejected) at every scale."""
    posted = Account(AccountType.VARIATION_MARGIN_POSTED, DEALER_A)
    received = Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_B)
    margin = EntryCategory.VARIATION_MARGIN_POSTED
    batches: list[tuple[Entry, ...]] = [
        _cash_entry(1, margin, posted, FREE_CASH, 3.0),
        _cash_entry(1, EntryCategory.VARIATION_MARGIN_RECEIVED, FREE_CASH, received, 1.0),
        revalue_netting_set(2, CLOSE, DEALER_A, 0.0, 2.0)
        + revalue_netting_set(3, CLOSE, DEALER_A, 2.0, -1.5),
        coupon_received(10, EventPosition.SECURITIES_INFLOWS, "T5", 0.725),
        _cash_entry(10, margin, posted, FREE_CASH, fraction * 8.725),
        _cash_entry(11, margin, posted, FREE_CASH, (1.0 - fraction) * 8.725 + 0.5),
    ]
    base, base_statuses = _replay(batches, 1.0)
    scaled, scaled_statuses = _replay(batches, factor)
    assert base_statuses == [True, True, True, True, True, False]
    assert scaled_statuses == base_statuses
    for account, balance in base.balances().items():
        assert scaled.balance(account) == pytest.approx(balance * factor, rel=1e-12, abs=1e-12)
    assert _invariant_statuses(scaled) == _invariant_statuses(base)
    assert base.balance(FREE_CASH) == pytest.approx((1.0 - fraction) * 8.725)
