"""Hand-calculated cases of the first-order model on the reference configuration.

Synthetic parameter fixture: swap sensitivity 0.026845634074580085 per bp for a notional
of 60, so 0.000447427 per unit per bp. Reference book: free cash 10.00; forwards short 20
(Dealer A) and 10 (Dealer B); pay-fixed swaps of 30 with each dealer; overnight repo 16,
term repo 12 maturing on day 10 and 12 on day 20; lender cap 60; standby limit 5; free
Treasuries T2 24 and T5 15; repo pool T5 25 and T10 20.
"""

import numpy as np
import pytest
from sizing_testing import (
    HORIZON,
    equity_path,
    named_scenario,
    rate_path,
    reference_config,
    scenario,
    synthetic_parameters,
)

from marginbound.sizing.model import (
    BUFFER_RESTORE_NOTES,
    BufferRestore,
    Deadline,
    ObligationClass,
    PathOutcomes,
    Policy,
    SizingOptions,
    policy_note,
    prepare_book,
    run_model,
)
from marginbound.sizing.paths import DEFAULT_NODES, deterministic_paths, flat_paths
from marginbound.sizing.sensitivities import FloatArray, SizingBook


def _book(**options: object) -> SizingBook:
    return prepare_book(
        reference_config(),
        synthetic_parameters(),
        SizingOptions(**options),  # type: ignore[arg-type]
    )


def _failure(outcome: PathOutcomes) -> tuple[int, Deadline, ObligationClass, str, float, float]:
    key = outcome.obligations[int(outcome.obligation[0])]
    return (
        int(outcome.failure_day[0]),
        Deadline(int(outcome.deadline[0])),
        key.obligation,
        key.counterparty,
        float(outcome.unmet[0]),
        float(outcome.free_cash_at_failure[0]),
    )


def _cash(outcome: PathOutcomes) -> FloatArray:
    assert outcome.free_cash_close is not None
    trace: FloatArray = outcome.free_cash_close[0]
    return trace


@pytest.mark.parametrize("policy", list(Policy))
def test_sizing_flat_normal_no_failure_cash_unchanged(policy: Policy) -> None:
    """No market move, normal regime: no call, no repayment, free cash 10.00 every day."""
    outcome = run_model(_book(), flat_paths(HORIZON), named_scenario("normal"), policy, trace=True)
    assert not outcome.failed[0]
    np.testing.assert_array_equal(_cash(outcome), np.full(HORIZON + 1, 10.0))


def test_sizing_equity_rise_fails_at_second_dealer_call() -> None:
    """Equity +40% at the day-1 close, no availability, standby 0, no sales.

    V_A(1) = -20 x 0.40 = -8.00 and V_B(1) = -10 x 0.40 = -4.00, called on day 2 against free
    cash 10.00. Dealer A (larger) is paid first: 10.00 - 8.00 = 2.00 left; Dealer B's 4.00
    fails at the cash deadline with 4.00 - 2.00 = 2.00 unmet. First-order NAV at the day-2
    close: 100 + 40 x 0.40 - 12.00 = 104.00.
    """
    outcome = run_model(
        _book(standby_limit=0.0),
        equity_path({1: 1.4}),
        scenario(availability=0.0),
        Policy.NO_SALES,
        trace=True,
    )
    assert outcome.failed[0]
    day, deadline, obligation, counterparty, unmet, cash = _failure(outcome)
    assert (day, deadline, obligation, counterparty) == (
        2,
        Deadline.CASH,
        ObligationClass.VARIATION_MARGIN,
        "dealer_b",
    )
    assert unmet == pytest.approx(2.0, abs=1e-12)
    assert cash == pytest.approx(2.0, abs=1e-12)
    assert _cash(outcome)[2] == pytest.approx(2.0, abs=1e-12)
    assert outcome.nav_at_failure[0] == pytest.approx(104.0, abs=1e-9)
    assert outcome.peak_obligation[0] == pytest.approx(12.0, abs=1e-12)


def test_sizing_equity_rise_survives_with_uncommitted_borrowing() -> None:
    """The same move with availability 1: the decision borrows 12.00 - 10.00 = 2.00
    (within min(60 - 40, 39 x 0.95) = 20.00), both calls are paid and free cash ends day 2
    at 0.00; with no further move there is no further call."""
    outcome = run_model(
        _book(standby_limit=0.0),
        equity_path({1: 1.4}),
        scenario(availability=1.0),
        Policy.NO_SALES,
        trace=True,
    )
    assert not outcome.failed[0]
    assert _cash(outcome)[2] == pytest.approx(0.0, abs=1e-12)
    assert _cash(outcome)[HORIZON] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("policy", list(Policy))
@pytest.mark.parametrize(("limit", "unmet"), [(5.0, 1.0), (0.0, 6.0)])
def test_sizing_overnight_withdrawal_is_a_boundary(
    policy: Policy, limit: float, unmet: float
) -> None:
    """Overnight rollover 0 on day 5, no availability, flat market.

    The 16.00 overnight principal is due in the securities window against free cash 10.00
    and the standby: 16.00 - 10.00 - 5.00 = 1.00 unmet with standby 5, and
    16.00 - 10.00 = 6.00 with standby 0. Notice is same-day, so no sale can settle in time.
    """
    outcome = run_model(
        _book(standby_limit=limit),
        flat_paths(HORIZON),
        scenario(onset_day=5, rollover_onset=0.0, availability=0.0),
        policy,
    )
    day, deadline, obligation, counterparty, missing, cash = _failure(outcome)
    assert (day, deadline, obligation, counterparty) == (
        5,
        Deadline.SECURITIES,
        ObligationClass.OVERNIGHT_REPO,
        "repo_lender",
    )
    assert missing == pytest.approx(unmet, abs=1e-12)
    assert cash == pytest.approx(10.0 + limit, abs=1e-12)


def test_sizing_severe_flat_no_sales_fails_at_first_term_maturity() -> None:
    """Severe regime, flat market, no sales.

    Day 5: 0.75 x 16 = 12.00 overnight not rolled, paid from 10.00 cash and a standby draw of
    2.00. Term 1 (12.00) is not renewed; on day 10 it meets 0.00 cash and the remaining
    standby 3.00: 12.00 - 3.00 = 9.00 unmet at the securities deadline.
    """
    outcome = run_model(_book(), flat_paths(HORIZON), named_scenario("severe"), Policy.NO_SALES)
    day, deadline, obligation, _, unmet, cash = _failure(outcome)
    assert (day, deadline, obligation) == (10, Deadline.SECURITIES, ObligationClass.TERM_REPO)
    assert outcome.obligations[int(outcome.obligation[0])].detail == "term_1"
    assert unmet == pytest.approx(9.0, abs=1e-12)
    assert cash == pytest.approx(3.0, abs=1e-12)


@pytest.mark.parametrize("policy", [Policy.BUFFER, Policy.WATERFALL])
def test_sizing_severe_flat_survives_by_unwinding_on_notice(policy: Policy) -> None:
    """Severe regime, flat market: acting on the non-renewal notices by unwinding pool
    collateral for settlement on the maturity dates survives to day 30.

    Buffer: day 5 sells 10 + 3 - 0 = 13.00 of T2 (3.00 is tomorrow's overnight not rolled
    at today's 0.25), so free cash is 13.00 from day 6; on day 9 it unwinds 10 + 12 - 13 =
    9.00 of pool collateral against term 1, applied on day 10 with 3.00 of cash; day 19
    unwinds 12.00 against term 2. Free cash ends at 10.00.
    """
    outcome = run_model(_book(), flat_paths(HORIZON), named_scenario("severe"), policy, trace=True)
    assert not outcome.failed[0]
    if policy is Policy.BUFFER:
        assert _cash(outcome)[6] == pytest.approx(13.0, abs=1e-9)
        assert _cash(outcome)[HORIZON] == pytest.approx(10.0, abs=1e-9)


def test_sizing_right_way_control_receives_margin_on_equity_rise() -> None:
    """Right-way control (forwards long): equity +40% gives V_A = +8.00 and V_B = +4.00,
    received at the day-2 cash deadline: free cash 10.00 + 12.00 = 22.00 from day 2."""
    outcome = run_model(
        _book(right_way_control=True),
        equity_path({1: 1.4}),
        named_scenario("normal"),
        Policy.NO_SALES,
        trace=True,
    )
    assert not outcome.failed[0]
    assert _cash(outcome)[1] == pytest.approx(10.0, abs=1e-12)
    assert _cash(outcome)[2] == pytest.approx(22.0, abs=1e-12)


def test_sizing_restricted_margin_stays_out_of_free_cash() -> None:
    """Control book, equity +40% at close 1 and back to the start at close 2.

    Usable: 12.00 received on day 2 (free cash 22.00) and returned on day 3 (10.00).
    Restricted: the 12.00 is held as restricted cash and returned from it, so free cash is
    10.00 throughout.
    """
    path = equity_path({1: 1.4, 2: 1.0})
    usable = run_model(
        _book(right_way_control=True), path, named_scenario("normal"), Policy.NO_SALES, trace=True
    )
    restricted = run_model(
        _book(right_way_control=True),
        path,
        named_scenario("normal"),
        Policy.NO_SALES,
        received_margin_restricted=True,
        trace=True,
    )
    assert not usable.failed[0] and not restricted.failed[0]
    assert _cash(usable)[2:4] == pytest.approx([22.0, 10.0], abs=1e-12)
    np.testing.assert_allclose(_cash(restricted), 10.0, atol=1e-12)


def test_sizing_transfer_below_minimum_is_not_made() -> None:
    """Minimum transfer 0.25 on the unrounded transfer.

    Close 1 at 1.01: V_A = -0.20, V_B = -0.10: neither is made (day 2 cash 10.00).
    Close 2 at 1.02: A's transfer -0.40 is made, B's -0.20 is not (day 3 cash 9.60).
    Close 3 at 1.03: A's -0.60 - (-0.40) = -0.20 is not made, B's -0.30 is (day 4 cash
    9.30).
    """
    outcome = run_model(
        _book(),
        equity_path({1: 1.01, 2: 1.02, 3: 1.03}),
        named_scenario("normal"),
        Policy.NO_SALES,
        trace=True,
    )
    assert not outcome.failed[0]
    assert _cash(outcome)[1:5] == pytest.approx([10.0, 10.0, 9.6, 9.3], abs=1e-12)


def test_sizing_uncommitted_cap_binds_at_twenty() -> None:
    """Equity +110% at close 1, standby 0: calls 22.00 (A) and 11.00 (B) on day 2.

    Uncommitted borrowing is min(1 x (60 - 40), 39 x 0.95 = 37.05) = 20.00: the cap binds.
    Free cash 10.00 + 20.00 = 30.00; A is paid (8.00 left) and B fails with 3.00 unmet.
    """
    outcome = run_model(
        _book(standby_limit=0.0),
        equity_path({1: 2.1}),
        named_scenario("normal"),
        Policy.NO_SALES,
    )
    day, deadline, obligation, counterparty, unmet, cash = _failure(outcome)
    assert (day, deadline, obligation, counterparty) == (
        2,
        Deadline.CASH,
        ObligationClass.VARIATION_MARGIN,
        "dealer_b",
    )
    assert unmet == pytest.approx(3.0, abs=1e-9)
    assert cash == pytest.approx(8.0, abs=1e-9)


def test_sizing_standby_refused_below_nav_floor() -> None:
    """Control book, no availability, standby 5, no sales.

    Equity -50% at close 1: NAV = 100 - 40 x 0.5 - 30 x 0.5 = 65.00 < 70.00, so the standby
    is refused on day 2. Calls A 10.00 and B 5.00 against 10.00: A is paid, B fails with
    5.00 unmet.
    Equity -40%: NAV = 100 - 16 - 12 = 72.00 >= 70.00; calls 8.00 + 4.00 = 12.00 are met
    with a standby draw of 2.00.
    """
    refused = run_model(
        _book(right_way_control=True),
        equity_path({1: 0.5}),
        scenario(availability=0.0),
        Policy.NO_SALES,
    )
    day, deadline, obligation, counterparty, unmet, _ = _failure(refused)
    assert (day, deadline, obligation, counterparty) == (
        2,
        Deadline.CASH,
        ObligationClass.VARIATION_MARGIN,
        "dealer_b",
    )
    assert unmet == pytest.approx(5.0, abs=1e-12)
    assert refused.standby_peak[0] == 0.0
    granted = run_model(
        _book(right_way_control=True),
        equity_path({1: 0.6}),
        scenario(availability=0.0),
        Policy.NO_SALES,
    )
    assert not granted.failed[0]
    assert granted.standby_peak[0] == pytest.approx(2.0, abs=1e-12)


def test_sizing_repo_topup_delivered_in_securities() -> None:
    """Every node +200 bp at close 1.

    Pool: 25 x (1 - 4.5 x 0.02) + 20 x (1 - 8.2 x 0.02) = 22.75 + 16.72 = 39.47; at 95%
    37.4965 against 40.00: deficit 2.5035, delivered in free T2 on day 2 with no cash.
    The pay-fixed swaps gain 30 x 0.000447427 x 200 = 2.68456 each, received on day 2:
    free cash 10.00 + 5.36913 at the end of day 2.
    """
    outcome = run_model(
        _book(), rate_path(1, 0.02), named_scenario("normal"), Policy.NO_SALES, trace=True
    )
    received = 2.0 * 30.0 * (0.026845634074580085 / 60.0) * 200.0
    assert not outcome.failed[0]
    assert _cash(outcome)[2] == pytest.approx(10.0 + received, abs=1e-9)


def test_sizing_tightened_flat_survives_every_policy() -> None:
    """Tightened, flat: 0.5 x 16 = 8.00 not rolled on day 5 is paid from 10.00 cash."""
    for policy in Policy:
        outcome = run_model(_book(), flat_paths(HORIZON), named_scenario("tightened"), policy)
        assert not outcome.failed[0]


def test_sizing_buffer_borrow_first_builds_borrowing_due_at_onset() -> None:
    """Buffer, equity +40% at close 1, onset day 5 with availability 0 there, standby 0.

    Day 2: calls 8.00 + 4.00 = 12.00 against 10.00; the waterfall borrows 2.00 and ends the
    day at 0.00. Restoring the 10.00 opening level:

    - borrow_first borrows a further 10.00: free cash 10.00 at the end of day 2,
      incremental borrowing 12.00. On day 5 availability is 0, so the 12.00 is due in the
      securities window against 10.00: failure, 2.00 unmet.
    - sell_first and sell_only sell T2 sized to 10.00 of proceeds net of the normal cost
      at prior-close prices; with rates flat the day-2 close prices are the same, so 10.00
      is received on day 3: free cash 0.00 at the end of day 2 and 10.00 at the end of
      day 3. On day 5 the 2.00 of incremental borrowing is repaid from 10.00; no failure.
    """
    path = equity_path({1: 1.4})
    terms = scenario(onset_day=5, availability=0.0)
    borrow = run_model(
        _book(standby_limit=0.0),
        path,
        terms,
        Policy.BUFFER,
        buffer_restore=BufferRestore.BORROW_FIRST,
        trace=True,
    )
    assert _cash(borrow)[2] == pytest.approx(10.0, abs=1e-9)
    day, deadline, obligation, counterparty, unmet, cash = _failure(borrow)
    assert (day, deadline, obligation, counterparty) == (
        5,
        Deadline.SECURITIES,
        ObligationClass.INCREMENTAL_BORROWING,
        "repo_lender",
    )
    assert unmet == pytest.approx(2.0, abs=1e-9)
    assert cash == pytest.approx(10.0, abs=1e-9)
    for restore in (BufferRestore.SELL_FIRST, BufferRestore.SELL_ONLY):
        sold = run_model(
            _book(standby_limit=0.0),
            path,
            terms,
            Policy.BUFFER,
            buffer_restore=restore,
            trace=True,
        )
        assert not sold.failed[0]
        assert _cash(sold)[2] == pytest.approx(0.0, abs=1e-9)
        assert _cash(sold)[3] == pytest.approx(10.0, abs=1e-9)
        assert sold.sold_value[0] >= 10.0 - 1e-9


def test_sizing_buffer_restore_has_no_effect_on_other_policies() -> None:
    """The restoration order applies to the buffer policy alone."""
    path = equity_path({1: 1.4})
    terms = scenario(onset_day=5, availability=0.0)
    for policy in (Policy.WATERFALL, Policy.NO_SALES):
        runs = [
            run_model(_book(standby_limit=0.0), path, terms, policy, buffer_restore=r, trace=True)
            for r in BufferRestore
        ]
        for other in runs[1:]:
            np.testing.assert_array_equal(_cash(other), _cash(runs[0]))
            assert other.failed[0] == runs[0].failed[0]
        assert policy_note(policy) is None
    assert {policy_note(Policy.BUFFER, r) for r in BufferRestore} == set(
        BUFFER_RESTORE_NOTES.values()
    )


def test_sizing_variation_margin_order_by_amount_called() -> None:
    """Control book, received margin restricted, no availability, standby 0, no sales.

    Close 1: equity +40%: A +8.00, B +4.00, received on day 2 and held restricted.
    Close 2: equity 1.10 and the 5-year node up by R = 8.00 / (30 u) bp, u the per-unit swap
    sensitivity: V_A = 20 x 0.10 - 8.00 = -6.00, V_B = 10 x 0.10 - 8.00 = -7.00.
    Day 3 calls: A 8.00 + 6.00 = 14.00 (8.00 returned from restricted, 6.00 cash), B 4.00 +
    7.00 = 11.00 (4.00 restricted, 7.00 cash). A has the larger amount called and is paid
    first: 10.00 - 6.00 = 4.00; B's 7.00 fails at the cash deadline with 3.00 unmet.
    """
    unit = 0.026845634074580085 / 60.0
    rise = 8.0 / (30.0 * unit) / 1e4
    ratio = np.ones((1, HORIZON + 1))
    ratio[0, 1] = 1.4
    ratio[0, 2:] = 1.1
    nodes = np.zeros((1, HORIZON + 1, len(DEFAULT_NODES)))
    nodes[0, 2:, DEFAULT_NODES.index(5.0)] = rise
    outcome = run_model(
        _book(right_way_control=True, standby_limit=0.0),
        deterministic_paths(ratio, nodes),
        scenario(availability=0.0),
        Policy.NO_SALES,
        received_margin_restricted=True,
    )
    day, deadline, obligation, counterparty, unmet, cash = _failure(outcome)
    assert (day, deadline, obligation, counterparty) == (
        3,
        Deadline.CASH,
        ObligationClass.VARIATION_MARGIN,
        "dealer_b",
    )
    assert unmet == pytest.approx(3.0, abs=1e-9)
    assert cash == pytest.approx(4.0, abs=1e-9)
