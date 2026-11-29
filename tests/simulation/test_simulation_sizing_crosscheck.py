"""Cross-check of the event engine against the first-order sizing model where the
approximation is exact.

In the plain setting nothing accrues, nothing is paid but principal and margin, notes do
not move with the equity index and the equity forwards are linear in it; an equity move
that is a whole number of percent gives margin calls on the 0.01 grid. On those paths the
first-order model's terms are the contract terms, so both models give the same outcome
in every funding regime and under every policy: the same failure day, obligation class
and unmet amount, or survival with the same free cash. Where the approximation leaves
something out (rate moves valued at the as-of sensitivities, interest, fees, coupons,
rounding), the two differ, and the difference is a finding of the cross-check, not a
defect of either model.
"""

from __future__ import annotations

import numpy as np
import pytest
from integration_testing import (
    TOLERANCE,
    conditions,
    flat,
    funding_lattice,
    funding_regimes,
    integrated,
    open_plain_funding,
    plain_config,
    plain_parameters,
    shifted,
)

from marginbound.simulation import STANDARD_POLICIES
from marginbound.sizing.funding import named_point, regime_scenario
from marginbound.sizing.model import Policy, run_model
from marginbound.sizing.paths import DEFAULT_NODES, deterministic_paths
from marginbound.sizing.sensitivities import build_book

SCENARIOS = ("normal", "tightened", "severe", "complete_withdrawal")
PATHS: dict[str, tuple[tuple[int, float], ...]] = {
    "flat": (),
    "equity +10% on day 3": ((3, 0.10),),
    "equity -20% on day 3": ((3, -0.20),),
    "equity +25% on day 3": ((3, 0.25),),
    "equity +40% on day 2": ((2, 0.40),),
}


@pytest.mark.parametrize("path_name", list(PATHS))
@pytest.mark.parametrize("policy", STANDARD_POLICIES)
@pytest.mark.parametrize("scenario_name", SCENARIOS)
def test_engine_and_first_order_model_agree(
    scenario_name: str, policy: str, path_name: str
) -> None:
    moves = PATHS[path_name]
    config = plain_config()
    regimes, lattice = funding_regimes(), funding_lattice()
    scenario = (
        named_point(lattice, scenario_name, config.standby.limit).scenario(lattice)
        if scenario_name == "complete_withdrawal"
        else regime_scenario(regimes, lattice, scenario_name)
    )
    horizon = config.time.horizon_days
    ratio = np.ones((1, horizon + 1))
    for day, move in moves:
        ratio[0, day:] *= 1.0 + move
    paths = deterministic_paths(
        ratio, np.zeros((1, horizon + 1, len(DEFAULT_NODES))), DEFAULT_NODES
    )
    approximate = run_model(
        build_book(config, plain_parameters()), paths, scenario, Policy(policy), trace=True
    )
    opened = open_plain_funding()
    path = flat(opened)
    for day, move in moves:
        path = shifted(path, day, equity_factor=1.0 + move)
    run = integrated(opened, conditions(scenario_name, config), policy, path=path, event_log=False)
    failure = run.record.failure
    assert (failure is not None) == bool(approximate.failed[0])
    if failure is not None:
        key = approximate.obligations[int(approximate.obligation[0])]
        assert failure.day == int(approximate.failure_day[0])
        assert str(failure.kind) == key.obligation.value
        assert failure.unmet_amount == pytest.approx(float(approximate.unmet[0]), abs=TOLERANCE)
    else:
        assert approximate.free_cash_close is not None
        assert run.record.daily[-1].free_cash == pytest.approx(
            float(approximate.free_cash_close[0, horizon]), abs=TOLERANCE
        )
