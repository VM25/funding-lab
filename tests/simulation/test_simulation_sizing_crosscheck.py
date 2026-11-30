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

In the reference setting the differences are recorded and asserted with what explains
them, on the flat path of the configuration grid: every cell agrees on survival, and on
the day and class of a failure, except the 6.4x configuration with cash 10 under severe
funding, where the model's standby equity share, applied to each new draw (a stated
simplification), leaves it unable to draw against equity that the engine, applying the
share to the whole amount drawn, accepts. Unmet amounts differ by what the model omits:
interest, coupons and that larger standby capacity.
"""

from __future__ import annotations

from pathlib import Path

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
    open_reference_funding,
    plain_config,
    plain_parameters,
    reference_parameters,
    shifted,
)

from marginbound.config.schema import load_fund_config
from marginbound.funding.actions import DrawStandby, parse_action
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import STANDBY_POOL
from marginbound.simulation import STANDARD_POLICIES
from marginbound.sizing.funding import named_point, regime_scenario
from marginbound.sizing.model import SIMPLIFICATIONS, Policy, run_model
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


GRID = Path(__file__).resolve().parents[2] / "config" / "grid"
SELLING = ("waterfall", "buffer", "borrowed_buffer")
PER_DRAW = "standby equity share limit applied to each new draw, not to the whole amount drawn"

type Outcome = tuple[int, str, float] | None
"""Failure day, obligation class and unmet amount; None for survival."""

SEVERE_FLAT: dict[tuple[str, str], tuple[Outcome, Outcome, str]] = {
    **{
        (point, "no_sales"): (
            (10, "term_repo", engine),
            (10, "term_repo", model),
            "interest and the day-10 coupon on T5, which the model omits",
        )
        for point, engine, model in (
            ("lev14-cash10", 8.3204, 9.0),
            ("lev24-cash10", 57.6038, 59.0),
            ("lev44-cash10", 156.1707, 159.0),
        )
    },
    **{
        (point, policy): (None, None, "")
        for point in ("lev14-cash10", "lev24-cash10", "lev44-cash10")
        for policy in SELLING
    },
    ("lev64-cash10", "no_sales"): (
        (6, "repo_deficit_cash", 11.3903),
        (6, "repo_cash_topup", 13.3805),
        "the model's standby capacity under its per-draw equity share",
    ),
    **{
        ("lev64-cash10", policy): (
            None,
            (6, "independent_amount_cash", 0.9515),
            "the model's standby capacity under its per-draw equity share",
        )
        for policy in SELLING
    },
    **{
        ("lev14-cash5", policy): (
            (5, "overnight_repo", 2.0135 if policy in ("no_sales", "waterfall") else 2.0),
            (5, "overnight_repo", 2.0),
            "overnight interest paid to day 5, which the model omits"
            if policy in ("no_sales", "waterfall")
            else "",
        )
        for policy in STANDARD_POLICIES
    },
}
"""Outcome of each grid configuration's flat path under severe funding in the engine and
in the first-order model, with what explains a difference."""


def _model_outcome(point: str, scenario_name: str, policy: str) -> Outcome:
    config = load_fund_config(GRID / f"{point}.json")
    horizon = config.time.horizon_days
    paths = deterministic_paths(
        np.ones((1, horizon + 1)), np.zeros((1, horizon + 1, len(DEFAULT_NODES))), DEFAULT_NODES
    )
    scenario = regime_scenario(funding_regimes(), funding_lattice(), scenario_name)
    result = run_model(build_book(config, reference_parameters()), paths, scenario, Policy(policy))
    if not result.failed[0]:
        return None
    key = result.obligations[int(result.obligation[0])]
    return int(result.failure_day[0]), key.obligation.value, float(result.unmet[0])


def _engine_outcome(point: str, scenario_name: str, policy: str) -> Outcome:
    config = load_fund_config(GRID / f"{point}.json")
    run = integrated(
        open_reference_funding(config), conditions(scenario_name, config), policy, event_log=False
    )
    failure = run.record.failure
    if failure is None:
        return None
    return failure.day, str(failure.kind), failure.unmet_amount


def _same(found: Outcome, expected: Outcome) -> bool:
    if found is None or expected is None:
        return found is expected
    return found[:2] == expected[:2] and abs(found[2] - expected[2]) < 5e-5


@pytest.mark.parametrize(("point", "policy"), sorted(SEVERE_FLAT))
def test_reference_flat_path_differences_are_explained(point: str, policy: str) -> None:
    engine, model, explanation = SEVERE_FLAT[(point, policy)]
    found_engine = _engine_outcome(point, "severe", policy)
    found_model = _model_outcome(point, "severe", policy)
    assert _same(found_engine, engine), found_engine
    assert _same(found_model, model), found_model
    if engine != model:
        assert explanation
    if engine is not None and model is not None:
        assert engine[0] == model[0]


@pytest.mark.parametrize("scenario_name", ["normal", "tightened"])
@pytest.mark.parametrize("point", ["lev14-cash10", "lev64-cash10", "lev14-cash5"])
def test_reference_flat_paths_survive_in_both_models(point: str, scenario_name: str) -> None:
    for policy in STANDARD_POLICIES:
        assert _engine_outcome(point, scenario_name, policy) is None
        assert _model_outcome(point, scenario_name, policy) is None


def test_the_engine_draws_against_equity_the_per_draw_limit_excludes() -> None:
    """6.4x with cash 10, severe, waterfall, flat path: on day 5 the engine draws 2.0135
    against T2 and on day 6 a further 0.977 against equity alone. That is within the
    contract's share, half of the 2.99 then drawn, but beyond the model's half of the new
    draw, so the model, which also has no free Treasury left, cannot draw and fails."""
    assert PER_DRAW in SIMPLIFICATIONS
    config = load_fund_config(GRID / "lev64-cash10.json")
    opened = open_reference_funding(config)
    run = integrated(opened, conditions("severe", config), "waterfall", event_log=False)
    draws = {
        record.day: parse_action(record.action)
        for record in run.record.actions
        if record.kind == "draw_standby" and record.accepted
    }
    assert set(draws) >= {5, 6}
    first, second = draws[5], draws[6]
    assert isinstance(first, DrawStandby) and isinstance(second, DrawStandby)
    assert [item.line for item in first.collateral] == ["T2"]
    assert [item.line for item in second.collateral] == ["EQ"]
    day6 = second.amount
    total = first.amount + day6
    share = config.standby.equity_max_share_of_drawn
    assert share * day6 < day6 <= share * total
    state = opened.state
    assert state.inventory.at("EQ", STANDBY_POOL) > 0.0
    assert state.ledger.balance(Account(AccountType.STANDBY_DRAWN)) >= total - TOLERANCE
