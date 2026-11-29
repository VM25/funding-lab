"""Collateral released and not yet back with the fund, across the components: release lags,
the notices of releases outstanding, and their exclusion from every later coverage test,
unwind acceptance and policy decision.

Plain setting. The constructed repo pool holds T5 22.2 and T10 20 (42.2 at par), short by
40 - 42.2 x 0.93 = 0.754 once the haircut is 7% (from day 6).
"""

from __future__ import annotations

import pytest
from integration_testing import (
    DEALER_A,
    TOLERANCE,
    Integrated,
    conditions,
    config_with,
    flat,
    integrated,
    lattice_point,
    open_plain_funding,
    plain_config,
    scripted,
    shifted,
)

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import pledge, release, sell
from marginbound.funding.collateral import COLLATERAL_RELEASE, CollateralRelease
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE, REPO_POOL, custodian
from marginbound.institution.positions import EventPosition
from marginbound.policies import DecisionView
from marginbound.simulation import PathStatus

DEFICIT = 40.0 - 42.2 * 0.93


def _short_pool(**updates: object) -> FundConfig:
    return config_with(
        plain_config(),
        {"inventory.3.market_value": 40.0 - 22.2, "inventory.4.market_value": 22.2, **updates},
    )


def _moves(run: Integrated, line: str) -> list[tuple[int, EventPosition, float]]:
    state = run.opened.state
    return [
        (r.moment.day, r.moment.position, r.quantity)
        for r in state.inventory.records
        if r.line == line and r.moment.day > 0
    ]


def test_repo_release_lag_of_two_days() -> None:
    """Release lag 2: 2.00 of T5 released on day 2 leaves the pool at the securities
    deadline of day 3 and is free on day 4; it is notified as outstanding, so an unwind on
    day 3 of more than the 25 - 2 = 23 still pledged is rejected, not failed in the
    inventory."""
    config = config_with(plain_config(), {"repo.release_lag_days": 2})
    opened = open_plain_funding(config)
    run = integrated(
        opened,
        conditions("normal", config),
        None,
        scripted({2: [release(REPO_POOL, [("T5", 2.0)])], 3: [sell("T5", 24.0, REPO_POOL)]}),
    )
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.actions(2)] == [True]
    assert [a.accepted for a in run.actions(3)] == [False]
    assert "releases still to complete" in run.actions(3)[0].reason
    assert _moves(run, "T5") == [(3, EventPosition.SECURITIES_DEADLINE, 2.0)]
    notices = [n for n in run.observation(3).notices if n.subject == COLLATERAL_RELEASE]
    assert [CollateralRelease.from_notice_value(n.value) for n in notices] == [
        CollateralRelease(REPO_POOL, "T5", 2.0, 3)
    ]
    view = DecisionView(run.observation(3), config)
    assert view.unflagged("T5", REPO_POOL) == pytest.approx(23.0, abs=TOLERANCE)
    assert view.repo_coverage(0.05).collateral == pytest.approx(43.0 * 0.95, abs=TOLERANCE)


def test_repo_release_lag_of_zero() -> None:
    """Release lag 0: the released T5 is free at the request itself."""
    config = config_with(plain_config(), {"repo.release_lag_days": 0})
    opened = open_plain_funding(config)
    run = integrated(
        opened,
        conditions("normal", config),
        None,
        scripted({2: [release(REPO_POOL, [("T5", 2.0)])]}),
    )
    assert run.record.status is PathStatus.VALID
    assert _moves(run, "T5") == [(2, EventPosition.DECISION, 2.0)]
    assert run.opened.state.inventory.at("T5", FREE) == pytest.approx(17.0, abs=TOLERANCE)


def test_independent_amount_release_lag_of_two_days() -> None:
    """Release lag 2 at dealer A's custodian: 0.05 of T2 released on day 1 stays there to
    the securities deadline of day 2 and no longer counts: the day-2 collateral is
    (3.75 - 0.05) x 0.98, and the same release requested again on day 2 is rejected."""
    config = config_with(plain_config(), {"agreements.0.independent_amount.release_lag_days": 2})
    opened = open_plain_funding(config)
    location = custodian(DEALER_A)
    run = integrated(
        opened,
        conditions("normal", config),
        None,
        scripted({1: [release(location, [("T2", 0.05)])], 2: [release(location, [("T2", 0.05)])]}),
    )
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.record.actions] == [True, False]
    assert _moves(run, "T2") == [(2, EventPosition.SECURITIES_DEADLINE, 0.05)]
    terms = run.observation(2).terms["independent_amount"]
    assert terms[f"collateral.{DEALER_A}"] == pytest.approx((3.75 - 0.05) * 0.98, abs=TOLERANCE)
    view = DecisionView(run.observation(2), config)
    assert view.ia_coverage(DEALER_A).collateral == pytest.approx(
        (3.75 - 0.05) * 0.98, abs=TOLERANCE
    )


def test_independent_amount_cash_release_payment_lag() -> None:
    """Multiplier 1.5 from day 6: dealer A's deficit 5.40 - 3.675 = 1.725 is paid in cash.
    2.00 of T2 pledged on day 7 (1.96 at 98%) makes it excess; its release on day 8, with a
    payment lag of 2 business days, is paid at 6a of day 10. On day 9 it is still in the
    custodian's account but no longer counts there."""
    updates = {"agreements.0.independent_amount.cash_collateral.release_payment_lag_days": 2}
    config = config_with(plain_config(), updates)
    opened = open_plain_funding(config)
    location = custodian(DEALER_A)
    deficit = 5.40 - 3.75 * 0.98
    run = integrated(
        opened,
        lattice_point(config, multiplier=1.5),
        None,
        scripted({7: [pledge(location, [("T2", 2.0)])], 8: [release(location, cash=deficit)]}),
    )
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.actions(8)] == [True]
    account = Account(AccountType.CASH_INDEPENDENT_AMOUNT, DEALER_A)
    assert run.observation(9).balance(account) == pytest.approx(deficit, abs=TOLERANCE)
    view = DecisionView(run.observation(9), config)
    assert view.cash_held(location) == pytest.approx(0.0, abs=TOLERANCE)
    assert view.ia_coverage(DEALER_A).collateral == pytest.approx(
        (3.75 + 2.0) * 0.98, abs=TOLERANCE
    )
    assert run.day(10).free_cash - run.day(9).free_cash == pytest.approx(deficit, abs=TOLERANCE)
    assert run.day(9).free_cash == pytest.approx(run.day(8).free_cash, abs=TOLERANCE)


def test_released_cash_margin_is_excluded_from_the_unwind_test() -> None:
    """The 0.754 deficit of the constructed pool is paid in cash on day 6; with 1.00 of T2
    pledged on day 8 it is excess and its release on day 9 is paid at 6a of day 10. At the
    day-10 decision it is still in the lender's account but no longer collateral: with
    unwind proceeds going to free cash, an unwind of 0.50 of T5 leaves
    (43.2 - 0.5) x 0.93 = 39.711 against 40 and is rejected, short by 0.289."""
    config = _short_pool(**{"repo.unwind_application_order": ["free_cash"]})
    opened = open_plain_funding(config)
    run = integrated(
        opened,
        lattice_point(config, haircut=0.07),
        None,
        scripted(
            {
                8: [pledge(REPO_POOL, [("T2", 1.0)])],
                9: [release(REPO_POOL, cash=DEFICIT)],
                10: [sell("T5", 0.5, REPO_POOL)],
            }
        ),
    )
    assert run.record.status is PathStatus.VALID
    assert [a.accepted for a in run.actions(9)] == [True]
    assert [a.accepted for a in run.actions(10)] == [False]
    assert "0.289000" in run.actions(10)[0].reason
    observation = run.observation(10)
    assert observation.balance(Account(AccountType.CASH_MARGIN_REPO_LENDER)) == pytest.approx(
        DEFICIT, abs=TOLERANCE
    )
    view = DecisionView(observation, config)
    assert view.cash_held(REPO_POOL) == pytest.approx(0.0, abs=TOLERANCE)
    assert view.repo_coverage(0.07).collateral == pytest.approx(43.2 * 0.93, abs=TOLERANCE)


def test_policy_releases_excess_cash_first() -> None:
    """Every free Treasury sold on day 5, so the waterfall can elect only the 0.0673 of T2
    released from the custodians on day 1 against the day-6 deficit; the rest, 0.754 -
    0.0673 x 0.93, is paid in cash. Rates fall 100 bp at the close of day 7, so the pool
    has excess on day 8: the waterfall releases the cash margin first, then securities in
    the pledge order, and does not release the same cash again on day 9."""
    config = _short_pool()
    opened = open_plain_funding(config)
    nodes = len(flat(opened)[0].node_rates)
    run = integrated(
        opened,
        lattice_point(config, haircut=0.07),
        "waterfall",
        scripted({5: [sell("T2", 24.0), sell("T5", 17.8)]}),
        path=shifted(flat(opened), 7, node_shift=(-0.01,) * nodes),
    )
    assert run.record.status is PathStatus.VALID
    assert all(a.accepted for a in run.record.actions)
    freed = (3.75 * 0.98 - 3.60 * 1.02) / 0.98 + (2.25 * 0.98 - 2.10 * 1.02) / 0.98
    cash_part = DEFICIT - freed * 0.93
    releases = [a for a in run.actions(8) if a.kind == "release_repo"]
    assert len(releases) == 1
    assert releases[0].action["cash"] == pytest.approx(cash_part, abs=TOLERANCE)
    securities = releases[0].action["securities"]
    assert isinstance(securities, list)
    assert [item["line"] for item in securities if isinstance(item, dict)] == ["T2", "T5"]
    assert not [a for a in run.actions(9) if a.kind == "release_repo" and a.action["cash"]]
    assert run.day(9).free_cash - run.day(8).free_cash == pytest.approx(cash_part, abs=TOLERANCE)
    assert run.opened.state.ledger.balance(Account(AccountType.CASH_MARGIN_REPO_LENDER)) == (
        pytest.approx(0.0, abs=TOLERANCE)
    )
