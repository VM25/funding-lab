"""Hand-calculated cases of the first-order model on the reference configuration.

Synthetic parameter fixture: swap sensitivity 0.026845634074580085 per bp for a notional
of 60, so 0.000447427 per unit per bp. Reference book: free cash 10.00; forwards short 20
(Dealer A) and 10 (Dealer B); pay-fixed swaps of 30 with each dealer; overnight repo 16,
term repo 12 maturing on day 10 and 12 on day 20; lender cap 60; standby limit 5; free
Treasuries T2 24 and T5 15; repo pool T5 25 and T10 20.
"""

import dataclasses

import numpy as np
import pytest
from sizing_testing import (
    CONFIG_DIR,
    HORIZON,
    control_config,
    equity_path,
    named_scenario,
    rate_path,
    reference_config,
    scenario,
    synthetic_parameters,
)

from marginbound.config.schema import FundConfig, load_fund_config
from marginbound.sizing.model import (
    Deadline,
    ObligationClass,
    PathOutcomes,
    Policy,
    SizingOptions,
    pledge_order,
    prepare_book,
    run_model,
)
from marginbound.sizing.paths import DEFAULT_NODES, deterministic_paths, flat_paths
from marginbound.sizing.sensitivities import FloatArray, SizingBook, SizingError


def _book(config: FundConfig | None = None, **options: object) -> SizingBook:
    return prepare_book(
        reference_config() if config is None else config,
        synthetic_parameters(),
        SizingOptions(**options),  # type: ignore[arg-type]
    )


def _control(**options: object) -> SizingBook:
    return _book(control_config(), **options)


def _grid_point(label: str) -> FundConfig:
    return load_fund_config(CONFIG_DIR / "grid" / f"{label}.json")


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


@pytest.mark.parametrize("policy", [Policy.WATERFALL, Policy.BUFFER, Policy.BORROWED_BUFFER])
def test_sizing_severe_flat_survives_by_raising_cash_ahead_of_maturities(policy: Policy) -> None:
    """Severe regime, flat market, reference: the selling policies survive to day 30.

    Day 5: 12.00 not rolled is paid from 10.00 cash and a standby draw of 2.00; tomorrow's
    overnight not rolled at today's 0.25 is 0.75 x 4 = 3.00. Free Treasuries are sold
    first (shortest first), so the reference raises every amount from free T2 and T5 and
    never needs an unwind:

    - waterfall: 3.00 sold on day 5; on day 9 (the business day before term 1 matures)
      12 - 3 = 9.00; on day 19 12.00: 24.00 of proceeds, free cash 0.00 from day 10;
    - buffer and borrowed buffer: 3 + 10 = 13.00 on day 5 (free cash 13.00 from day 6),
      9.00 on day 9 and 12.00 on day 19: 34.00, free cash 10.00 from day 10. With
      availability 0 from onset the borrowed buffer cannot borrow, so it sells as the
      buffer does.
    """
    outcome = run_model(_book(), flat_paths(HORIZON), named_scenario("severe"), policy, trace=True)
    assert not outcome.failed[0]
    assert outcome.unwound_value[0] == 0.0
    if policy is Policy.WATERFALL:
        assert outcome.sold_value[0] == pytest.approx(24.0, abs=1e-9)
        assert _cash(outcome)[6] == pytest.approx(3.0, abs=1e-9)
        assert _cash(outcome)[HORIZON] == pytest.approx(0.0, abs=1e-9)
    else:
        assert outcome.sold_value[0] == pytest.approx(34.0, abs=1e-9)
        assert _cash(outcome)[6] == pytest.approx(13.0, abs=1e-9)
        assert _cash(outcome)[HORIZON] == pytest.approx(10.0, abs=1e-9)


def test_sizing_severe_flat_unwinds_where_free_treasuries_fall_short() -> None:
    """Severe regime, flat market, 2.4x leverage with cash 10 (free T2 31.73; repo pool T2
    23.60, T5 84.44, T10 42.22; term tranches 62.00 each; independent amount 4.57 and 3.07
    against 4.80 and 3.20 of T2 posted).

    No sales: day 5 pays 12.00 from 10.00 cash and 2.00 of standby; term 1 (62.00) fails
    on day 10 against the remaining standby 3.00: 59.00 unmet.

    Waterfall: day 5 sets aside T2 for tomorrow's independent-amount calls at the notified
    multiplier 1.5 ((6.855 - 4.704) / 0.98 and (4.605 - 3.136) / 0.98) and sells 3.00 of T2
    net of the severe cost 0.25%. Day 9 needs 62 - 3 = 59.00: the remaining free T2,
    31.73 - 2 / 0.93 - 3 / 0.9975 - 2.151 / 0.98 - 1.469 / 0.98 = 22.8781, raises 22.8209;
    the rest, 36.1791, is unwound from the pool (T2, then T10). Day 19 unwinds 62.00 against
    term 2. Unwound 98.1791 of 124.00 raised; no failure.
    """
    book = _book(_grid_point("lev24-cash10"))
    severe = named_scenario("severe")
    held = run_model(book, flat_paths(HORIZON), severe, Policy.NO_SALES)
    day, deadline, obligation, _, unmet, cash = _failure(held)
    assert (day, deadline, obligation) == (10, Deadline.SECURITIES, ObligationClass.TERM_REPO)
    assert unmet == pytest.approx(59.0, abs=1e-9)
    assert cash == pytest.approx(3.0, abs=1e-9)
    sold = run_model(book, flat_paths(HORIZON), severe, Policy.WATERFALL)
    assert not sold.failed[0]
    free_t2 = 31.73 - 2.0 / 0.93 - 3.0 / 0.9975 - 2.151 / 0.98 - 1.469 / 0.98
    assert sold.sold_value[0] == pytest.approx(124.0, abs=1e-9)
    assert sold.unwound_value[0] == pytest.approx(124.0 - 3.0 - free_t2 * 0.9975, abs=1e-9)


def test_sizing_coverage_deficit_in_securities_then_cash() -> None:
    """6.4x leverage, cash 10, flat, independent-amount multiplier 1.5 effective day 6.

    Dealer A: 8.45 x 1.5 = 12.675 against 8.80 x 0.98 = 8.624 posted: 4.051 called. Dealer
    B: 6.95 x 1.5 = 10.425 against 7.25 x 0.98 = 7.105: 3.32. The free T2 of 2.63 counts
    2.5774 and is delivered to Dealer A in the securities window; A's remaining 1.4736 and
    B's 3.32 are paid in cash at the cash deadline: free cash 10 - 4.7936 = 5.2064.
    """
    outcome = run_model(
        _book(_grid_point("lev64-cash10")),
        flat_paths(HORIZON),
        scenario(onset_day=5, multiplier=1.5),
        Policy.NO_SALES,
        trace=True,
    )
    assert not outcome.failed[0]
    a_cash = 8.45 * 1.5 - 8.8 * 0.98 - 2.63 * 0.98
    b_cash = 6.95 * 1.5 - 7.25 * 0.98
    assert _cash(outcome)[5] == pytest.approx(10.0, abs=1e-9)
    assert _cash(outcome)[6] == pytest.approx(10.0 - a_cash - b_cash, abs=1e-9)


def test_sizing_pledge_order_is_shortest_first() -> None:
    book = _book()
    assert [book.line_ids[i] for i in pledge_order(book)] == ["T2", "T5", "T10"]


def test_sizing_right_way_control_receives_margin_on_equity_rise() -> None:
    """Right-way control configuration (config/control.json: forwards long, swaps receive
    fixed): equity +40% gives V_A = +8.00 and V_B = +4.00, received at the day-2 cash
    deadline: free cash 10.00 + 12.00 = 22.00 from day 2."""
    book = _control()
    assert book.name == "control"
    np.testing.assert_allclose(book.equity_delta, [20.0, 10.0])
    outcome = run_model(
        _control(),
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
    usable = run_model(_control(), path, named_scenario("normal"), Policy.NO_SALES, trace=True)
    restricted = run_model(
        _control(),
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
        _control(),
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
        _control(),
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


def test_sizing_borrowed_buffer_fails_where_buffer_survives() -> None:
    """Equity +40% at close 1, onset day 5 with availability 0 there, standby 0.

    Day 2: calls 8.00 + 4.00 = 12.00 against 10.00; both policies borrow 2.00 for the day
    and end it at 0.00 before restoring the 10.00 opening level:

    - borrowed buffer borrows a further 10.00: free cash 10.00 at the end of day 2,
      incremental borrowing 12.00. On day 5 availability is 0, so the 12.00 is due in the
      securities window against 10.00: failure, 2.00 unmet.
    - buffer sells T2 sized to 10.00 of proceeds net of the normal cost at prior-close
      prices; with rates flat the day-2 close prices are the same, so 10.00 is received on
      day 3: free cash 0.00 at the end of day 2 and 10.00 at the end of day 3. On day 5 the
      2.00 of incremental borrowing is repaid from 10.00 and a further 2.00 of T2 is sold
      to restore the level: 12.00 sold in all; no failure.
    """
    path = equity_path({1: 1.4})
    terms = scenario(onset_day=5, availability=0.0)
    borrowed = run_model(_book(standby_limit=0.0), path, terms, Policy.BORROWED_BUFFER, trace=True)
    assert _cash(borrowed)[2] == pytest.approx(10.0, abs=1e-9)
    assert borrowed.borrowed_peak[0] == pytest.approx(12.0, abs=1e-9)
    day, deadline, obligation, counterparty, unmet, cash = _failure(borrowed)
    assert (day, deadline, obligation, counterparty) == (
        5,
        Deadline.SECURITIES,
        ObligationClass.INCREMENTAL_BORROWING,
        "repo_lender",
    )
    assert unmet == pytest.approx(2.0, abs=1e-9)
    assert cash == pytest.approx(10.0, abs=1e-9)
    sold = run_model(_book(standby_limit=0.0), path, terms, Policy.BUFFER, trace=True)
    assert not sold.failed[0]
    assert _cash(sold)[2] == pytest.approx(0.0, abs=1e-9)
    assert _cash(sold)[3] == pytest.approx(10.0, abs=1e-9)
    assert sold.sold_value[0] == pytest.approx(12.0, abs=1e-9)
    assert _cash(sold)[HORIZON] == pytest.approx(10.0, abs=1e-9)
    assert sold.borrowed_peak[0] == pytest.approx(2.0, abs=1e-9)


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
        _control(standby_limit=0.0),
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


def _standby_book() -> SizingBook:
    """Reference book with its opening state replaced: no free cash and no free Treasuries,
    a standby draw of 2.00 outstanding against 3.00 of T2 in the standby pool. First-order
    NAV at the as-of close: pool 45 + standby pool 3 + custodians 6 + equity 40 - repo 40 -
    standby 2 = 52.00, below 70% of the opening NAV of 100, so the standby condition fails
    on day 1 and the 2.00 drawn is due in the securities window of day 2."""
    book = _book()
    free = book.free.copy()
    free[: book.n_treasury] = 0.0
    standby_pool = np.zeros(book.n_lines)
    standby_pool[book.line_ids.index("T2")] = 3.0
    return dataclasses.replace(
        book, free=free, standby_pool=standby_pool, standby_drawn=2.0, opening_cash=0.0
    )


def test_sizing_unwind_proceeds_repay_standby_principal() -> None:
    """Standby principal of 2.00 falls due on day 2 against no free cash.

    No sales: the repayment fails at the securities deadline of day 2 with 2.00 unmet.

    Waterfall: on day 1 tomorrow's known obligation is the 2.00 of standby principal. With no
    free Treasuries, pool collateral is unwound: the pool has no T2, so T10 is taken,
    2.00 / (1 - 0.00015) = 2.0003 of value, accepted because coverage after removal is
    (45 - 2.0003) x 0.95 = 40.85 >= 40. At settlement on day 2 the net proceeds of 2.00 are
    applied to the standby principal due in that day's securities window: nothing is paid
    from free cash, nothing is left over and no failure occurs.
    """
    book = _standby_book()
    held = run_model(book, flat_paths(HORIZON), named_scenario("normal"), Policy.NO_SALES)
    day, deadline, obligation, counterparty, unmet, cash = _failure(held)
    assert (day, deadline, obligation, counterparty) == (
        2,
        Deadline.SECURITIES,
        ObligationClass.STANDBY_REPAYMENT,
        "repo_lender",
    )
    assert unmet == pytest.approx(2.0, abs=1e-12)
    assert cash == 0.0
    unwound = run_model(
        book, flat_paths(HORIZON), named_scenario("normal"), Policy.WATERFALL, trace=True
    )
    assert not unwound.failed[0]
    assert unwound.unwound_value[0] == pytest.approx(2.0, abs=1e-12)
    assert unwound.sold_value[0] == pytest.approx(2.0, abs=1e-12)
    np.testing.assert_allclose(_cash(unwound), 0.0, atol=1e-12)


def test_sizing_projected_coverage_call_met_in_securities() -> None:
    """Independent-amount multiplier 1.5 notified on day 5, effective day 6, flat market,
    buffer policy (target: tomorrow's obligations plus the opening free cash of 10.00).

    Reference: the day-6 calls, A 3.60 x 1.5 - 3.675 = 1.725 and B 2.10 x 1.5 - 2.205 =
    0.945, are met in free T2 (24.00), so the projection carries no cash need and nothing is
    sold: free cash 10.00 throughout.

    6.4x leverage with cash 10: free T2 of 2.63 (2.5774 at 98%) is set aside for Dealer A's
    4.051; the remainder 1.4736 and B's 3.32 are a projected cash need of 4.7936, raised on
    day 5 by selling equity (no free Treasuries are left and nothing is due to the lender).
    The sale settles on day 6 before the cash deadline: free cash 10.00 + 4.7936 - 4.7936.
    """
    terms = scenario(onset_day=5, multiplier=1.5)
    reference = run_model(_book(), flat_paths(HORIZON), terms, Policy.BUFFER, trace=True)
    assert not reference.failed[0]
    assert reference.sold_value[0] == 0.0
    np.testing.assert_allclose(_cash(reference), 10.0, atol=1e-12)
    levered = run_model(
        _book(_grid_point("lev64-cash10")), flat_paths(HORIZON), terms, Policy.BUFFER, trace=True
    )
    assert not levered.failed[0]
    cash_need = (8.45 * 1.5 - 8.8 * 0.98 - 2.63 * 0.98) + (6.95 * 1.5 - 7.25 * 0.98)
    assert cash_need == pytest.approx(4.7936, abs=1e-9)
    assert levered.sold_value[0] == pytest.approx(cash_need, abs=1e-9)
    assert levered.unwound_value[0] == 0.0
    assert _cash(levered)[6] == pytest.approx(10.0, abs=1e-9)


def test_sizing_tail_flags_stop_at_the_failure_day() -> None:
    """Equity +40% at close 1, no availability, standby 0, no sales: failure on day 2. A day
    beyond the window range on day 2 counts; one on day 3 comes after the failure and does
    not. On a surviving path every day to the horizon counts."""
    book = _book(standby_limit=0.0)
    path = equity_path({1: 1.4})
    for equity_day, node_day, expected in ((2, 0, (True, False)), (3, 2, (False, True))):
        flagged = dataclasses.replace(
            path,
            first_beyond_day=np.array([min(d for d in (equity_day, node_day) if d > 0)]),
            first_equity_beyond_day=np.array([equity_day]),
            first_node_beyond_day=np.array([node_day]),
        )
        outcome = run_model(book, flagged, scenario(availability=0.0), Policy.NO_SALES)
        assert int(outcome.failure_day[0]) == 2
        assert (bool(outcome.equity_beyond[0]), bool(outcome.node_beyond[0])) == expected
    survivor = dataclasses.replace(
        flat_paths(HORIZON),
        first_beyond_day=np.array([HORIZON]),
        first_equity_beyond_day=np.array([HORIZON]),
        first_node_beyond_day=np.array([0]),
    )
    outcome = run_model(_book(), survivor, named_scenario("normal"), Policy.WATERFALL)
    assert not outcome.failed[0]
    assert bool(outcome.equity_beyond[0]) and not bool(outcome.node_beyond[0])


def test_sizing_normal_haircut_must_match_the_configuration() -> None:
    terms = scenario()
    other = dataclasses.replace(terms, normal=dataclasses.replace(terms.normal, repo_haircut=0.07))
    with pytest.raises(SizingError, match="normal repo haircut"):
        run_model(_book(), flat_paths(HORIZON), other, Policy.WATERFALL)
