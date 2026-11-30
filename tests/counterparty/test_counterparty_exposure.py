"""Exposure-only run: hand-calculated exposure cases, close-out boundaries, the
default-contingent move, the close-out periods and the structural properties."""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterparty"))

import numpy as np
import pytest
from counterparty_testing import (
    DEALER_A,
    DEALER_B,
    config_with,
    configuration,
    engine_path,
    flat,
    opened,
    parameters,
    sample,
    shifted,
)

from marginbound.config.schema import FundConfig
from marginbound.counterparty.exposure import (
    AGGREGATE,
    ExposureConfiguration,
    ExposureMeasure,
    exposure_profiles,
    netting_set_paths,
    simulated_exposure_profiles,
)
from marginbound.counterparty.types import CloseOutTiming, CounterpartyError
from marginbound.instruments.context import OvernightFixings, ValuationContext
from marginbound.margin.variation import call_for
from marginbound.market.paths import MarketPaths
from marginbound.market.state import MarketState
from marginbound.market.streams import PRODUCTION, PathBlock

TOLERANCE = 1e-9
"""Hand-calculated cases, USD millions."""
M = ExposureMeasure


def _paths(rows: Sequence[Sequence[MarketState]]) -> MarketPaths:
    """Market paths holding constructed engine paths, one row each."""
    count, days = len(rows), len(rows[0])
    return MarketPaths(
        path_ids=np.arange(count, dtype=np.int64),
        dates=tuple(state.date for state in rows[0]),
        node_years=rows[0][0].node_maturities_years,
        node_rates=np.array([[state.node_rates for state in row] for row in rows]),
        equity_index=np.array([[state.equity_index for state in row] for row in rows]),
        equity_innovation_sum=np.zeros((count, days)),
        equity_beyond_range=np.zeros((count, days), dtype=bool),
        node_beyond_range=np.zeros((count, days), dtype=bool),
    )


def _levels(path: Sequence[MarketState], level: Callable[[int], float]) -> tuple[MarketState, ...]:
    """``path`` with the index at the close of day ``t`` set to ``level(t)`` from day 1."""
    return tuple(
        state if state.day == 0 else dataclasses.replace(state, equity_index=level(state.day))
        for state in path
    )


def _plain() -> ExposureConfiguration:
    return ExposureConfiguration.build(configuration("plain"), parameters("plain"))


def _reference(config: FundConfig | None = None) -> ExposureConfiguration:
    base = configuration("reference") if config is None else config
    return ExposureConfiguration.build(base, parameters("reference"))


def _plain_path(level: Callable[[int], float]) -> MarketPaths:
    return _paths([_levels(flat(opened("plain")), level)])


# Hand-calculated cases, plain setting ---------------------------------------------------------


def test_equity_fall_gives_exposure_until_margin_arrives() -> None:
    """Equities -10% at the day-1 close: ``V_A = 2.00``, ``V_B = 1.00`` from day 1; each dealer
    pays its margin at the day-2 cash deadline. Current exposure 2.00 and 1.00 at the day-1
    close only; close-out exposure 2.00 and 1.00 for defaults on days 1 and 2 (no collateral
    settled before; with ``M = 1`` the day-1 default is valued at the day-1 close, as
    ``t_c`` is floored at 0), zero from day 3; nothing is posted collateral."""
    result = exposure_profiles(_plain(), _plain_path(lambda day: 90.0))
    for dealer, amount in ((DEALER_A, 2.0), (DEALER_B, 1.0)):
        item = result.netting_sets[dealer]
        assert item.value[0, 1:] == pytest.approx(np.full(40, amount), abs=TOLERANCE)
        assert item.collateral[0, :2] == pytest.approx([0.0, 0.0], abs=TOLERANCE)
        assert item.collateral[0, 2:] == pytest.approx(np.full(39, amount), abs=TOLERANCE)
        assert np.all(item.posted == 0.0)
        assert np.all(item.unpaid_at_open == 0.0)
        current = result.series(M.CURRENT, dealer)[0]
        assert current[1] == pytest.approx(amount, abs=TOLERANCE)
        assert np.all(np.abs(current[2:]) <= TOLERANCE)
        uncollateralised = result.series(M.CURRENT_UNCOLLATERALISED, dealer)[0]
        assert uncollateralised[1:] == pytest.approx(np.full(30, amount), abs=TOLERANCE)
        for period in (10, 5, 1):
            close_out = result.series(M.CLOSE_OUT, dealer, period)[0]
            assert close_out[:3] == pytest.approx([0.0, amount, amount], abs=TOLERANCE)
            assert np.all(np.abs(close_out[3:]) <= TOLERANCE)
            assert np.all(result.series(M.CLOSE_OUT_POSTED_COLLATERAL, dealer, period) == 0.0)
            unco = result.series(M.CLOSE_OUT_UNCOLLATERALISED, dealer, period)[0]
            assert unco[1:] == pytest.approx(np.full(30, amount), abs=TOLERANCE)
    aggregate = result.profile(M.CLOSE_OUT, AGGREGATE, 10)
    assert aggregate.expected[1] == pytest.approx(3.0, abs=TOLERANCE)
    weights = result.profile(M.CURRENT, DEALER_A).weights
    assert weights[1] == 3.0 and weights[2] == 1.0 and math.fsum(weights) == 46.0
    profile = result.profile(M.CURRENT, DEALER_A)
    assert profile.epe == pytest.approx(2.0 * 3.0 / 46.0, abs=TOLERANCE)
    assert profile.effective_epe == pytest.approx(2.0, abs=TOLERANCE)
    close_out_profile = result.profile(M.CLOSE_OUT, DEALER_A, 10)
    assert close_out_profile.epe == pytest.approx(2.0 * 4.0 / 46.0, abs=TOLERANCE)


def test_margin_posted_then_returned_is_posted_collateral_exposure() -> None:
    """Equities +10% on days 1-4, back to 100 from day 5: the fund posts 2.00 to Dealer A at
    the day-2 deadline and it is returned at the day-6 deadline. A default on days 3-6 leaves
    a claim of 2.00 for the posted margin, all of it the posted-collateral part (zero
    replacement cost); with ``M = 1`` only the day-6 default does, as ``XE(tau) = CE(tau-1)``."""
    result = exposure_profiles(_plain(), _plain_path(lambda day: 110.0 if day <= 4 else 100.0))
    item = result.netting_sets[DEALER_A]
    assert item.posted[0, 2:6] == pytest.approx([2.0] * 4, abs=TOLERANCE)
    assert np.all(item.posted[0, 6:] == 0.0)
    current = result.series(M.CURRENT, DEALER_A)[0]
    assert current[5] == pytest.approx(2.0, abs=TOLERANCE)
    assert np.all(np.abs(np.delete(current, 5)) <= TOLERANCE)
    total = result.series(M.CLOSE_OUT, DEALER_A, 10)[0]
    posted = result.series(M.CLOSE_OUT_POSTED_COLLATERAL, DEALER_A, 10)[0]
    replacement = result.series(M.CLOSE_OUT_REPLACEMENT_COST, DEALER_A, 10)[0]
    expected = np.zeros(31)
    expected[3:7] = 2.0
    assert total == pytest.approx(expected, abs=TOLERANCE)
    assert posted == pytest.approx(expected, abs=TOLERANCE)
    assert np.all(np.abs(replacement) <= TOLERANCE)
    one_day = result.series(M.CLOSE_OUT, DEALER_A, 1)[0]
    expected_one = np.zeros(31)
    expected_one[6] = 2.0
    assert one_day == pytest.approx(expected_one, abs=TOLERANCE)
    assert np.all(result.series(M.CLOSE_OUT_UNCOLLATERALISED, DEALER_A, 10) == 0.0)


def test_claim_with_margin_posted_splits_into_both_parts() -> None:
    """Equities +10% on days 1-4, then -5% from day 5: ``V_A = +1.00`` from day 5 while 2.00
    is still posted. A default on days 3-6 gives ``XE = 1.00 + 2.00 = 3.00``: posted part
    2.00, replacement-cost part 1.00. On day 6 the fund's 2.00 is returned and 1.00
    delivered to it, so from day 7 the exposure is zero."""
    result = exposure_profiles(_plain(), _plain_path(lambda day: 110.0 if day <= 4 else 95.0))
    item = result.netting_sets[DEALER_A]
    assert item.collateral[0, 6:] == pytest.approx(np.full(35, 1.0), abs=TOLERANCE)
    total = result.series(M.CLOSE_OUT, DEALER_A, 10)[0]
    posted = result.series(M.CLOSE_OUT_POSTED_COLLATERAL, DEALER_A, 10)[0]
    replacement = result.series(M.CLOSE_OUT_REPLACEMENT_COST, DEALER_A, 10)[0]
    assert total[3:7] == pytest.approx([3.0] * 4, abs=TOLERANCE)
    assert posted[3:7] == pytest.approx([2.0] * 4, abs=TOLERANCE)
    assert replacement[3:7] == pytest.approx([1.0] * 4, abs=TOLERANCE)
    assert np.all(np.abs(total[7:]) <= TOLERANCE)
    assert total[1:3] == pytest.approx([1.0, 1.0], abs=TOLERANCE)
    assert np.all(posted[1:3] == 0.0)


def test_default_on_day_one_and_day_thirty_use_the_close_out_dates() -> None:
    """Day 1: no collateral exists, ``t_x = 10`` at ``M = 10`` and ``5`` at ``M = 5``. Day 30:
    the close-out values fall in the extension (``t_x = 38`` and ``33``); with ``M = 1`` it is
    fixed at day 29. Equities -10% from the day-10 close and again from the day-32 close."""
    level = lambda day: (100.0 if day < 10 else 90.0) if day < 32 else 81.0  # noqa: E731
    result = exposure_profiles(_plain(), _plain_path(level))
    item = result.netting_sets[DEALER_A]
    assert item.value[0, 38] == pytest.approx(3.8, abs=TOLERANCE)
    by_period = {p: result.series(M.CLOSE_OUT, DEALER_A, p)[0] for p in (10, 5, 1)}
    assert by_period[10][1] == pytest.approx(2.0, abs=TOLERANCE)
    assert by_period[5][1] == pytest.approx(0.0, abs=TOLERANCE)
    assert by_period[1][1] == pytest.approx(0.0, abs=TOLERANCE)
    assert by_period[10][30] == pytest.approx(3.8 - 2.0, abs=TOLERANCE)
    assert by_period[5][30] == pytest.approx(3.8 - 2.0, abs=TOLERANCE)
    assert by_period[1][30] == pytest.approx(0.0, abs=TOLERANCE)
    timing = CloseOutTiming()
    assert timing.dates(30).valuation_day == 38
    assert not timing.dates(30).settles_in_horizon()
    assert timing.dates(21).settles_in_horizon() and not timing.dates(22).settles_in_horizon()


def test_default_contingent_move_on_a_flat_path() -> None:
    """``J = -10%`` on the flat plain path: Dealer A's short forward gains
    ``-J n S = 2.00`` (Dealer B 1.00) in every close-out valued on or after the default day,
    with the collateral balance unchanged. With ``M = 1`` the value is fixed at ``tau - 1``
    before the move for every default from day 2; for a day-1 default ``t_c`` is floored at
    0 and ``t_x = 1 = tau``, so the move enters there."""
    result = exposure_profiles(_plain(), _plain_path(lambda day: 100.0), moves=(0.0, -0.10))
    for dealer, amount in ((DEALER_A, 2.0), (DEALER_B, 1.0)):
        assert np.all(result.series(M.CLOSE_OUT, dealer, 10, 0.0) == 0.0)
        for period in (10, 5):
            moved = result.series(M.CLOSE_OUT, dealer, period, -0.10)[0]
            assert moved[1:] == pytest.approx(np.full(30, amount), abs=TOLERANCE)
        one_day = result.series(M.CLOSE_OUT, dealer, 1, -0.10)[0]
        assert one_day[1] == pytest.approx(amount, abs=TOLERANCE)
        assert np.all(one_day[2:] == 0.0)
    aggregate = result.profile(M.CLOSE_OUT, AGGREGATE, 10, -0.10)
    assert aggregate.expected[1:] == pytest.approx(np.full(30, 3.0), abs=TOLERANCE)


# Reference setting: expected values as formulae ----------------------------------------------


def test_reference_equity_fall_by_formula() -> None:
    """Equities -10% at the day-1 close of the flat reference path. Values come from the
    scalar instrument formulas, balances from the margin component's call arithmetic on each
    previous close, unpaid interest from the overnight rate on the balance at each open, and
    ``XE(tau) = max(V(t_x) + U(tau) - C(tau - 1), 0)`` with ``t_x`` of the contract terms."""
    setting = _reference()
    states = shifted(flat(opened("reference")), 1, equity_factor=0.9)
    result = exposure_profiles(setting, _paths([states]), moves=(0.0, -0.05))
    fixings = OvernightFixings.from_states(states)
    rate = setting.initial.base_overnight_rate
    for dealer in (DEALER_A, DEALER_B):
        terms = setting.agreement(dealer).variation_margin
        value = [
            setting.portfolio.netting_set_value(
                dealer, ValuationContext(s, setting.spread, setting.calendar, fixings)
            )
            for s in states
        ]
        received, posted, unpaid = [0.0], [0.0], [0.0]
        january = february = 0.0
        for day in range(1, 41):
            gap = (states[day].date - states[day - 1].date).days
            for night in range(gap):
                share = (posted[-1] - received[-1]) * rate / 360.0
                when = states[day - 1].date.toordinal() + night
                if when < states[0].date.replace(year=2026, month=2, day=1).toordinal():
                    january += share
                else:
                    february += share
            unpaid.append((january if day <= 23 else 0.0) + february)
            transfer = call_for(terms, value[day - 1], received[-1], posted[-1])
            received.append(transfer.received_after)
            posted.append(transfer.posted_after)
        item = result.netting_sets[dealer]
        assert item.value[0] == pytest.approx(value, abs=TOLERANCE)
        assert item.posted[0] == pytest.approx(posted, abs=TOLERANCE)
        assert item.collateral[0] == pytest.approx(
            np.array(received) - np.array(posted), abs=TOLERANCE
        )
        assert item.unpaid_at_open[0] == pytest.approx(unpaid, abs=TOLERANCE)
        assert received[2] == pytest.approx(math.ceil(value[1] / 0.01 - 1e-9) * 0.01, abs=1e-12)
        timing = setting.timing(dealer)
        for period in (10, 5, 1):
            for move in (0.0, -0.05):
                series = result.series(M.CLOSE_OUT, dealer, period, move)[0]
                for tau in range(1, 31):
                    dates = dataclasses.replace(timing, margin_period=period).dates(tau)
                    state = states[dates.valuation_day]
                    if dates.valuation_day >= tau:
                        state = dataclasses.replace(
                            state, equity_index=state.equity_index * (1.0 + move)
                        )
                    moved = setting.portfolio.netting_set_value(
                        dealer, ValuationContext(state, setting.spread, setting.calendar, fixings)
                    )
                    collateral = received[tau - 1] - posted[tau - 1]
                    expected = max(moved + unpaid[tau] - collateral, 0.0)
                    assert abs(series[tau] - expected) <= TOLERANCE, (dealer, period, move, tau)
        assert np.max(result.series(M.CLOSE_OUT, dealer, 10)[0]) > 0.9


# Structural properties ------------------------------------------------------------------------


def test_one_day_close_out_period_is_unaffected_by_the_move() -> None:
    """With ``M = 1`` the close-out value is fixed before the shift for every default from
    day 2: the move changes nothing there, bit for bit."""
    result = exposure_profiles(
        _reference(), sample("reference", "equity_stressed"), moves=(0.0, -0.05, -0.10)
    )
    for dealer in (*result.dealers, AGGREGATE):
        for measure in (M.CLOSE_OUT, M.CLOSE_OUT_POSTED_COLLATERAL, M.CLOSE_OUT_UNCOLLATERALISED):
            base = result.series(measure, dealer, 1, 0.0)
            for move in (-0.05, -0.10):
                assert np.array_equal(result.series(measure, dealer, 1, move)[:, 2:], base[:, 2:])
        for period in (5, 10):
            base = result.series(M.CLOSE_OUT, dealer, period, 0.0)
            moved = result.series(M.CLOSE_OUT, dealer, period, -0.10)
            assert np.mean(moved[:, 1:]) > np.mean(base[:, 1:])


def test_one_day_close_out_exposure_is_the_previous_current_exposure_plus_interest() -> None:
    setting = _reference()
    paths = sample("reference")
    result = exposure_profiles(setting, paths)
    for dealer in result.dealers:
        item = result.netting_sets[dealer]
        one_day = result.series(M.CLOSE_OUT, dealer, 1)
        expected = np.maximum(
            item.value[:, 1:30] + item.unpaid_at_open[:, 2:31] - item.collateral[:, 1:30], 0.0
        )
        assert np.array_equal(one_day[:, 2:31], expected)


def test_independent_amount_reduces_no_exposure() -> None:
    """The independent amount posted by the fund is segregated: doubling every schedule rate
    or posting it in cash leaves every exposure array unchanged."""
    base = configuration("reference")
    updates: dict[str, object] = {}
    for index, agreement in enumerate(base.agreements):
        prefix = f"agreements.{index}.independent_amount"
        updates[f"{prefix}.equity_forward_rate"] = (
            2 * agreement.independent_amount.equity_forward_rate
        )
        updates[f"{prefix}.swap_rates.from_2y_to_5y"] = 0.04
    variant = config_with(base, updates)
    paths = sample("reference")
    first = exposure_profiles(_reference(base), paths, margin_periods=(10,))
    second = exposure_profiles(_reference(variant), paths, margin_periods=(10,))
    for key, profile in first.profiles.items():
        other = second.profiles[key]
        assert np.array_equal(profile.expected, other.expected)
        assert all(
            np.array_equal(a.value, b.value)
            for a, b in zip(profile.quantiles, other.quantiles, strict=True)
        )


def test_a_trade_change_at_dealer_b_leaves_dealer_a_unchanged() -> None:
    base = configuration("reference")
    index = next(i for i, t in enumerate(base.trades) if t.trade_id == "B-EQF")
    variant = config_with(
        base, {f"trades.{index}.notional": 25.0, f"trades.{index}.position": "long"}
    )
    paths = sample("reference")
    first = netting_set_paths(_reference(base), paths)
    second = netting_set_paths(_reference(variant), paths)
    for name in ("value", "collateral", "posted", "unpaid_at_open", "equity_exposure"):
        assert np.array_equal(getattr(first[DEALER_A], name), getattr(second[DEALER_A], name))
    assert not np.array_equal(first[DEALER_B].value, second[DEALER_B].value)


def test_no_netting_across_netting_sets() -> None:
    """With Dealer B's forward long, an equity fall makes ``V_A > 0`` and ``V_B < 0``. The
    aggregate is the sum of each set's own exposure, not the exposure of the summed values."""
    base = configuration("plain")
    index = next(i for i, t in enumerate(base.trades) if t.trade_id == "B-EQF")
    variant = config_with(base, {f"trades.{index}.position": "long"})
    setting = ExposureConfiguration.build(variant, parameters("plain"))
    result = exposure_profiles(setting, _plain_path(lambda day: 90.0))
    a, b = result.netting_sets[DEALER_A], result.netting_sets[DEALER_B]
    assert a.value[0, 1] == pytest.approx(2.0, abs=TOLERANCE)
    assert b.value[0, 1] == pytest.approx(-1.0, abs=TOLERANCE)
    for measure in (M.CURRENT, M.CURRENT_UNCOLLATERALISED):
        aggregate = result.series(measure, AGGREGATE)
        assert aggregate[0, 1] == pytest.approx(2.0, abs=TOLERANCE)
        netted = max(a.value[0, 1] + b.value[0, 1] - a.collateral[0, 1] - b.collateral[0, 1], 0.0)
        assert netted == pytest.approx(1.0, abs=TOLERANCE)
    close_out = result.series(M.CLOSE_OUT, AGGREGATE, 10)
    assert close_out[0, 1] == pytest.approx(2.0, abs=TOLERANCE)
    paths = sample("reference")
    reference = exposure_profiles(_reference(), paths, margin_periods=(5,))
    for measure in (M.CURRENT, M.CLOSE_OUT, M.CLOSE_OUT_REPLACEMENT_COST):
        period = None if measure is M.CURRENT else 5
        total = reference.series(measure, AGGREGATE, period)
        parts = sum(reference.series(measure, d, period) for d in reference.dealers)
        assert np.array_equal(total, np.zeros_like(total) + parts)


def test_scaling_every_amount_scales_every_exposure() -> None:
    """Notionals, threshold, minimum transfer amount and rounding times 4: every monetary
    output times 4."""
    base = configuration("reference")
    factor = 4.0
    updates: dict[str, object] = {}
    for index, trade in enumerate(base.trades):
        updates[f"trades.{index}.notional"] = factor * trade.notional
    for index, agreement in enumerate(base.agreements):
        prefix = f"agreements.{index}.variation_margin"
        terms = agreement.variation_margin
        updates[f"{prefix}.threshold"] = factor * 0.05
        updates[f"{prefix}.minimum_transfer_amount"] = factor * terms.minimum_transfer_amount
        updates[f"{prefix}.rounding"] = factor * terms.rounding
    unit = {f"agreements.{i}.variation_margin.threshold": 0.05 for i in range(len(base.agreements))}
    paths = sample("reference")
    small = exposure_profiles(_reference(config_with(base, unit)), paths, moves=(0.0, -0.1))
    large = exposure_profiles(_reference(config_with(base, updates)), paths, moves=(0.0, -0.1))
    for dealer in small.dealers:
        for name in ("value", "collateral", "posted", "unpaid_at_open", "equity_exposure"):
            a = getattr(small.netting_sets[dealer], name)
            b = getattr(large.netting_sets[dealer], name)
            assert np.max(np.abs(b - factor * a)) <= 1e-12 * (1.0 + np.max(np.abs(b)))
    for key, profile in small.profiles.items():
        other = large.profiles[key]
        assert np.max(np.abs(other.expected - factor * profile.expected)) <= 1e-11
        assert other.epe == pytest.approx(factor * profile.epe, rel=1e-12, abs=1e-12)
        assert np.array_equal(other.positive.count, profile.positive.count)


def test_results_do_not_depend_on_chunking_or_the_block() -> None:
    setting = _reference()
    model_paths = sample("reference", "full", None, 64)
    whole = exposure_profiles(setting, model_paths, margin_periods=(10, 1))
    pieces = exposure_profiles(setting, model_paths, margin_periods=(10, 1), chunk_size=7)
    for dealer in whole.dealers:
        for name in ("value", "collateral", "posted", "unpaid_at_open", "equity_exposure"):
            assert np.array_equal(
                getattr(whole.netting_sets[dealer], name),
                getattr(pieces.netting_sets[dealer], name),
            )
    for key, profile in whole.profiles.items():
        other = pieces.profiles[key]
        assert np.array_equal(profile.expected, other.expected)
        assert profile.epe == other.epe
    later = sample("reference", "full", None, 8, PRODUCTION, 20)
    alone = netting_set_paths(setting, later)
    for dealer in whole.dealers:
        assert np.array_equal(alone[dealer].value, whole.netting_sets[dealer].value[20:28])
        assert np.array_equal(
            alone[dealer].collateral, whole.netting_sets[dealer].collateral[20:28]
        )


def test_simulated_run_equals_the_run_on_held_paths() -> None:
    from counterparty_testing import model

    setting = _reference()
    market = model("reference")
    block = PathBlock(PRODUCTION, 0, 64)
    streamed = simulated_exposure_profiles(setting, market, block, chunk_size=10)
    held = exposure_profiles(setting, sample("reference"))
    assert np.array_equal(streamed.path_ids, held.path_ids)
    for key, profile in held.profiles.items():
        other = streamed.profiles[key]
        assert np.array_equal(profile.expected, other.expected)
        for a, b in zip(profile.quantiles, other.quantiles, strict=True):
            assert np.array_equal(a.value, b.value)


def test_engine_path_and_array_path_agree() -> None:
    """The arrays used here are the numbers the engine consumes for the same path."""
    paths = sample("reference")
    states = engine_path(paths, 5)
    rebuilt = _paths([states])
    assert np.array_equal(rebuilt.node_rates[0], paths.node_rates[5])
    assert np.array_equal(rebuilt.equity_index[0], paths.equity_index[5])


# Errors and boundaries ------------------------------------------------------------------------


def test_zero_exposure_on_the_plain_flat_path() -> None:
    result = exposure_profiles(_plain(), _plain_path(lambda day: 100.0))
    for profile in result.profiles.values():
        assert np.all(profile.expected == 0.0)
        assert profile.epe == 0.0
        assert np.all(profile.positive.count == 0)
        assert np.all(profile.positive.upper_bound[1:] == pytest.approx(0.95))
        assert all(np.all(q.value == 0.0) for q in profile.quantiles)
        assert all(np.all(q.precision_met()) for q in profile.quantiles)


def test_trade_cash_flow_inside_the_window_is_invalid_input() -> None:
    """A forward settling inside the close-out extension is refused, by the configuration's
    own validation and by the exposure configuration."""
    base = configuration("reference")
    updates = {
        f"trades.{i}.settlement_date": "2026-02-20"
        for i, trade in enumerate(base.trades)
        if trade.trade_id.endswith("EQF")
    }
    with pytest.raises(ValueError, match="cash flow"):
        config_with(base, updates)
    setting = _reference()
    forwards = tuple(
        dataclasses.replace(f, settlement_date=setting.dates[35])
        for f in setting.portfolio.forwards
    )
    portfolio = dataclasses.replace(setting.portfolio, forwards=forwards)
    with pytest.raises(CounterpartyError, match="trade cash flow"):
        dataclasses.replace(setting, portfolio=portfolio)


def test_market_paths_must_match_the_configuration() -> None:
    setting = _reference()
    paths = sample("reference")
    short = dataclasses.replace(
        paths,
        dates=paths.dates[:31],
        node_rates=paths.node_rates[:, :31],
        equity_index=paths.equity_index[:, :31],
    )
    with pytest.raises(CounterpartyError):
        exposure_profiles(setting, short)
    broken = paths.equity_index.copy()
    broken[3, 7] = np.nan
    with pytest.raises(CounterpartyError):
        exposure_profiles(setting, dataclasses.replace(paths, equity_index=broken))
    moved = paths.node_rates.copy()
    moved[:, 0, 2] += 1e-4
    with pytest.raises(CounterpartyError):
        exposure_profiles(setting, dataclasses.replace(paths, node_rates=moved))
    with pytest.raises(CounterpartyError):
        exposure_profiles(_plain(), paths)
    with pytest.raises(CounterpartyError):
        exposure_profiles(setting, paths, chunk_size=0)
    with pytest.raises(CounterpartyError):
        exposure_profiles(setting, paths, margin_periods=(0,))
    with pytest.raises(CounterpartyError):
        exposure_profiles(setting, paths, moves=(-1.0,))
    with pytest.raises(CounterpartyError):
        exposure_profiles(setting, paths, levels=(1.0,))
    result = exposure_profiles(setting, paths, margin_periods=(10,))
    with pytest.raises(CounterpartyError):
        result.profile(M.CLOSE_OUT, DEALER_A, 5)
    with pytest.raises(CounterpartyError):
        result.series(M.CLOSE_OUT, DEALER_A)
    with pytest.raises(CounterpartyError):
        result.series(M.CURRENT, "dealer_z")
