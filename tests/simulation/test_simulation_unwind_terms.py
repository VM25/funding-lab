"""Unwind terms on the engine and in the common validator: both value an unwind with the
configured application order and scope of the lender's dues, at the contract's T+1
settlement.

Reference setting, normal funding, flat path. An unwind of T10 decided on day 9 settles on
day 10 against term 1's principal and interest. With the contract's order the proceeds
repay term 1 and then prepay the overnight tranche, so up to about 19.80 of T10 can be
unwound; with the prepayment left out of the order the proceeds beyond the dues become
free cash and only about 2.95 keeps the pool covered.
"""

from __future__ import annotations

import pytest
from integration_testing import (
    conditions,
    config_with,
    integrated,
    open_reference_funding,
    reference_config,
    scripted,
)

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import sell
from marginbound.institution.inventory import REPO_POOL
from marginbound.policies import ActionValidator

DAY = 9


def _outcomes(config: FundConfig, quantity: float) -> tuple[bool, bool]:
    """Acceptance of an unwind of ``quantity`` of T10 on day 9 by the engine and by the
    common validator on the same observation."""
    unwind = sell("T10", quantity, REPO_POOL)
    opened = open_reference_funding(config)
    run = integrated(
        opened, conditions("normal", config), None, scripted({DAY: [unwind]}), event_log=False
    )
    validation = ActionValidator(config).validate(run.observation(DAY), [unwind])
    return run.actions(DAY)[0].accepted, validation.entries[0].validation.accepted


@pytest.mark.parametrize(
    ("updates", "accepted"),
    [
        ({}, {2.9: True, 3.0: True, 19.7: True, 19.9: False}),
        (
            {"repo.unwind_application_order": ["lender_due_today", "free_cash"]},
            {2.9: True, 3.0: False, 19.7: False, 19.9: False},
        ),
        (
            {
                "repo.unwind_application_order": [
                    "overnight_prepayment",
                    "lender_due_today",
                    "free_cash",
                ]
            },
            {2.9: True, 3.0: True, 19.7: True, 19.9: False},
        ),
        (
            {"repo.unwind_lender_due_scope": ["incremental", "standby"]},
            {2.9: True, 3.0: True, 19.7: True, 19.9: False},
        ),
    ],
)
def test_the_validator_values_unwinds_as_the_engine_does(
    updates: dict[str, object], accepted: dict[float, bool]
) -> None:
    config = config_with(reference_config(), updates)
    for quantity, expected in accepted.items():
        assert _outcomes(config, quantity) == (expected, expected), quantity


def test_the_validator_refuses_to_value_another_settlement_lag() -> None:
    """The engine refuses a lag other than T+1 before day 1; the validator, given such
    terms, rejects every unwind instead of valuing it on the next day's dues."""
    config = reference_config()
    opened = open_reference_funding(config)
    observation = integrated(opened, conditions("normal", config), None, None).observation(DAY)
    lagged = config_with(
        config, {"repo.unwind_settlement_lag_days": 2, "repo.unwind_term_maturity_lead_days": 2}
    )
    validation = ActionValidator(lagged).validate(observation, [sell("T10", 1.0, REPO_POOL)])
    assert not validation.entries[0].validation.accepted
    assert "next business day" in validation.entries[0].validation.reason
