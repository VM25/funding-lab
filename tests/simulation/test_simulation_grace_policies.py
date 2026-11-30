"""Rule policies under the grace sensitivity: an obligation overdue within its grace period
is judged again today, before today's obligations of its class, so it is among today's cash
needs.

Plain setting, one business day of grace on variation margin for both dealers, standby
limit 0. Index 145 at close 1: on day 2 the fund owes dealer A 9.00 and dealer B 4.50
against 10.00 of free cash. No uncommitted borrowing is available before day 3, so A's
9.00 is paid and B's 4.50 is overdue with 3.50 unmet. From day 3 borrowing is available
again.
"""

from __future__ import annotations

import pytest
from integration_testing import (
    DEALER_B,
    TOLERANCE,
    config_with,
    flat,
    integrated,
    open_plain_funding,
    plain_config,
    shifted,
)

from marginbound.config.schema import CostLevel, FundConfig
from marginbound.funding.actions import obligation_identifier
from marginbound.funding.regimes import FundingConditions, NormalTerms
from marginbound.policies import ActionValidator
from marginbound.simulation import ObligationKind, ObligationStatus, PathStatus

OVERDUE = obligation_identifier("variation_margin", ObligationKind.VARIATION_MARGIN, 2, DEALER_B)


def _config() -> FundConfig:
    updates: dict[str, object] = {}
    for index in (0, 1):
        updates[f"agreements.{index}.termination.grace_period_days"] = 1
        updates[f"agreements.{index}.termination.grace_obligations"] = ["variation_margin"]
    return config_with(plain_config(), updates)


def _funding(config: FundConfig) -> FundingConditions:
    """No uncommitted availability before day 3, full availability from day 3."""
    return FundingConditions.build(
        config,
        name="availability_from_day_3",
        onset_day=3,
        overnight_rollover_onset=1.0,
        overnight_rollover_after=1.0,
        uncommitted_availability=1.0,
        availability_lag_days=0,
        term_renewal=True,
        repo_haircut=config.repo.haircut,
        haircut_lag_days=0,
        liquidation_cost=CostLevel.NORMAL,
        liquidation_lag_days=0,
        ia_multiplier=None,
        ia_notice_offset_days=0,
        standby_limit=0.0,
        normal=NormalTerms(uncommitted_availability=0.0),
    )


def test_an_overdue_payment_is_a_cash_need_of_its_cure_day() -> None:
    config = _config()
    opened = open_plain_funding(config)
    run = integrated(
        opened, _funding(config), "no_sales", path=shifted(flat(opened), 1, equity_factor=1.45)
    )
    observation = run.observation(3)
    assert [(o.identifier, o.day) for o in observation.obligations_outstanding] == [(OVERDUE, 2)]
    view = ActionValidator(config).view(observation)
    assert view.cash_due_today == pytest.approx(4.50, abs=TOLERANCE)
    assert view.cash_resources_today == pytest.approx(1.00, abs=TOLERANCE)
    (borrowing,) = run.actions(3)
    assert borrowing.kind == "borrow" and borrowing.accepted
    assert borrowing.action["amount"] == pytest.approx(3.50, abs=TOLERANCE)
    cure = run.obligation(OVERDUE)
    assert cure.status is ObligationStatus.PAID
    assert cure.resolved is not None and cure.resolved.day == 3
    assert run.record.status is PathStatus.VALID
