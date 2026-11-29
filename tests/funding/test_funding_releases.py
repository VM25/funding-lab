"""Notices of collateral released and not yet back with the fund: their content, the day a
release completes and which releases are outstanding at a decision."""

from __future__ import annotations

import pytest

from marginbound.funding.collateral import (
    COLLATERAL_RELEASE,
    CollateralError,
    CollateralRelease,
    outstanding_releases,
    release_move_day,
    released_cash,
    released_quantities,
)
from marginbound.institution.inventory import FREE, REPO_POOL, STANDBY_POOL, custodian
from marginbound.institution.positions import EventPosition
from marginbound.simulation import Notice


def _notice(day: int, release: CollateralRelease) -> Notice:
    return Notice(day, EventPosition.DECISION, "repo", COLLATERAL_RELEASE, release.notice_value())


@pytest.mark.parametrize(("request_day", "lag", "expected"), [(3, 0, None), (3, 1, 3), (3, 2, 4)])
def test_move_day(request_day: int, lag: int, expected: int | None) -> None:
    """Securities free ``lag`` business days after the request leave at the securities
    deadline of the day before; with no lag they leave at the request."""
    assert release_move_day(request_day, lag) == expected


def test_move_day_refuses_a_negative_lag() -> None:
    with pytest.raises(CollateralError):
        release_move_day(3, -1)


@pytest.mark.parametrize(
    "release",
    [
        CollateralRelease(REPO_POOL, "T5", 2.5, 4),
        CollateralRelease(STANDBY_POOL, None, 0.75, 6),
        CollateralRelease(custodian("dealer_a"), "T2", 0.1, 2),
    ],
)
def test_notice_round_trip(release: CollateralRelease) -> None:
    assert CollateralRelease.from_notice_value(release.notice_value()) == release


@pytest.mark.parametrize(
    "value",
    [
        ("repo_pool", "T5", 1.0),
        ("nowhere", "T5", 1.0, 3),
        ("repo_pool", 5, 1.0, 3),
        ("repo_pool", "T5", "1.0", 3),
        ("repo_pool", "T5", 1.0, 3.0),
        ("repo_pool", "T5", -1.0, 3),
        ("free", "T5", 1.0, 3),
    ],
)
def test_malformed_notice(value: tuple[object, ...]) -> None:
    with pytest.raises(CollateralError):
        CollateralRelease.from_notice_value(value)  # type: ignore[arg-type]


def test_only_a_pool_or_custodian_releases() -> None:
    with pytest.raises(CollateralError):
        CollateralRelease(FREE, "T2", 1.0, 3)


def test_outstanding_at_a_decision() -> None:
    """A release is outstanding at the decisions after the day it was given, up to and
    including its completion day; the location is matched exactly."""
    notices = [
        _notice(2, CollateralRelease(REPO_POOL, "T5", 2.0, 3)),
        _notice(2, CollateralRelease(REPO_POOL, None, 0.5, 3)),
        _notice(3, CollateralRelease(REPO_POOL, "T5", 1.0, 3)),
        _notice(2, CollateralRelease(STANDBY_POOL, "T2", 4.0, 5)),
        Notice(2, EventPosition.DECISION, "repo", "other", 1.0),
    ]
    assert outstanding_releases(notices, REPO_POOL, 2) == ()
    assert released_quantities(notices, REPO_POOL, 3) == {"T5": 2.0}
    assert released_cash(notices, REPO_POOL, 3) == 0.5
    assert released_quantities(notices, REPO_POOL, 4) == {}
    assert released_cash(notices, REPO_POOL, 4) == 0.0
    assert released_quantities(notices, STANDBY_POOL, 5) == {"T2": 4.0}
    assert released_quantities(notices, custodian("dealer_a"), 3) == {}
