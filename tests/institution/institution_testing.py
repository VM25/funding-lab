"""Shared builders for the institution tests."""

from __future__ import annotations

from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE as FREE_LOCATION
from marginbound.institution.inventory import REPO_POOL, Inventory, custodian
from marginbound.institution.ledger import Entry, Ledger
from marginbound.institution.positions import EventPosition
from marginbound.institution.postings import opening_balance

DEALER_A = "dealer_a"
DEALER_B = "dealer_b"
LINES = ("T2", "T5", "T10")
EQUITY_LINE = "EQ"

REFERENCE_ASSETS: dict[Account, float] = {
    Account(AccountType.FREE_CASH): 10.0,
    Account(AccountType.SECURITIES, "T2"): 30.0,
    Account(AccountType.SECURITIES, "T5"): 40.0,
    Account(AccountType.SECURITIES, "T10"): 20.0,
    Account(AccountType.SECURITIES, EQUITY_LINE): 40.0,
}
REFERENCE_LIABILITIES: dict[Account, float] = {
    Account(AccountType.REPO_PRINCIPAL, "overnight"): 16.0,
    Account(AccountType.REPO_PRINCIPAL, "term_1"): 12.0,
    Account(AccountType.REPO_PRINCIPAL, "term_2"): 12.0,
}


def securities(line: str) -> Account:
    return Account(AccountType.SECURITIES, line)


def opening_entries() -> tuple[Entry, ...]:
    """Reference balance sheet: assets 140, repo 40 in three tranches, NAV 100."""
    entries: list[Entry] = []
    for account, amount in (*REFERENCE_ASSETS.items(), *REFERENCE_LIABILITIES.items()):
        entries.extend(opening_balance(account, amount))
    return tuple(entries)


def reference_ledger() -> Ledger:
    ledger = Ledger()
    ledger.post_all(opening_entries())
    return ledger


def reference_inventory() -> Inventory:
    """Opening encumbrance in market-value units: T5 25 and T10 20 in the repo pool, T2
    3.75 and 2.25 at the custodians, the rest free."""
    inventory = Inventory()
    day, position = 0, EventPosition.OPEN
    holdings = (
        ("T2", FREE_LOCATION, 24.0),
        ("T2", custodian(DEALER_A), 3.75),
        ("T2", custodian(DEALER_B), 2.25),
        ("T5", FREE_LOCATION, 15.0),
        ("T5", REPO_POOL, 25.0),
        ("T10", REPO_POOL, 20.0),
        (EQUITY_LINE, FREE_LOCATION, 40.0),
    )
    for line, location, quantity in holdings:
        inventory.receive(day, position, line, quantity, location, "opening state")
    return inventory
