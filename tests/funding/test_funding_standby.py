"""Committed standby facility: draws, conditions, repayment, coverage, cash margin, fee.

Hand cases, plain setting unless stated (notes at 1 per unit of face, equity at 100 per
index unit, zero rates, haircuts 7% on Treasuries and 25% on equity, equity counted up to
half the amount drawn), asserted to 1e-9:

* draw at the limit with exactly sufficient collateral: ``5.00`` against ``5 / 0.93`` of T2,
  pool collateral ``5 / 0.93 x 0.93 = 5.00``; free cash ``10 + 5``;
* equity cap: ``2.00`` against ``1 / 75`` index units (``100 x 0.75 / 75 = 1.00``, the cap
  ``0.5 x 2``) and ``1 / 0.93`` of T2 is exactly covered; with ``0.04`` units the equity
  still counts ``1.00`` and ``0.9 / 0.93`` of T2 leaves the draw short by ``0.10``;
* a request without enough collateral, ``1.00`` against ``1.00`` of T2, is short by
  ``1 - 0.93 = 0.07`` and rejected; the commitment continues;
* NAV below the covenant: with the equity index halved at the day-2 close NAV is
  ``100 + (40 - 30) x (0.5 - 1) = 95``, below a covenant of ``0.96 x 100``: the commitment
  ends on day 3, a draw that day is refused, and the ``2.00`` drawn is due at 6c on day 4;
* refused while an obligation is overdue, and refused after the cut-off (direct requests);
* commitment fee, rate 0.30%: ``0.003 / 360 x (5 x 6 + 3 x 7 + 5 x 18)`` paid on day 21 for
  ``[2025-12-31, 2026-01-31)`` with ``2.00`` drawn from day 3 (2026-01-06) to day 8
  (2026-01-13); none on day 1;
* standby share of the complete withdrawal of overnight funding: ``16.00`` due against
  ``10.00`` of cash and a ``5.00`` draw fails with exactly ``1.00`` unmet; with the limit
  at zero, ``6.00``;
* coverage deficit: ``2.00`` drawn against ``1.00`` of T2 and ``1 / 75`` units of equity
  after an equity fall of 20%: ``2 - 1 - 0.8 = 0.20`` called on day 3, met ``0.10`` in
  securities at 6d and ``0.10`` in cash at the cash deadline, or all in cash;
* cash margin counted at 100%, released only as excess and returned in full after
  repayment.

Reference setting: drawn interest at the overnight rate plus 1% across the four-day gap
before day 12, and the netting of cash-margin interest against standby interest.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Callable, Sequence

import pytest
from funding_testing import (
    LENDER,
    TOLERANCE,
    InjectingComponent,
    RecordingPolicy,
    conditions,
    config_with,
    flat,
    open_plain_funding,
    open_reference_funding,
    plain_config,
    reference_config,
    run,
    shocked,
)
from simulation_testing import principal_repaid, variation_margin

from marginbound.config.schema import FundConfig
from marginbound.funding.actions import (
    DrawStandby,
    draw_standby,
    pledge,
    release,
    repay_standby,
)
from marginbound.funding.regimes import FundingConditions
from marginbound.funding.standby import (
    STANDBY_COMMITMENT_ENDED,
    StandbyFacilityComponent,
)
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import FREE, STANDBY_POOL
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.positions import EventPosition, Moment
from marginbound.market.state import MarketState
from marginbound.simulation import (
    Action,
    Journal,
    Obligation,
    ObligationBook,
    ObligationKind,
    ObligationRecord,
    ObligationStatus,
    Observation,
    PathRecord,
    PathStatus,
    RecordSink,
    StepContext,
)

H_T = 0.07
H_E = 0.25
FEE = 0.003
FEE_ACCOUNT = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "standby_commitment_fee")
INTEREST_ACCOUNT = Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "standby")
MARGIN = Account(AccountType.CASH_MARGIN_STANDBY_LENDER)
DRAWN = Account(AccountType.STANDBY_DRAWN)

Rule = Callable[[Observation], Sequence[Action]]


def _on(actions: dict[int, Sequence[Action]]) -> Rule:
    def rule(observation: Observation) -> Sequence[Action]:
        return tuple(actions.get(observation.day, ()))

    return rule


def _scenario(
    actions: dict[int, Sequence[Action]],
    *,
    config: FundConfig | None = None,
    opened: OpenedInstitution | None = None,
    path: Callable[[OpenedInstitution], Sequence[MarketState]] | None = None,
    funding: FundingConditions | None = None,
    extra: Sequence[InjectingComponent] = (),
) -> tuple[PathRecord, StandbyFacilityComponent, RecordingPolicy, OpenedInstitution]:
    base = plain_config() if config is None else config
    institution = open_plain_funding(base) if opened is None else opened
    terms = conditions("normal", base) if funding is None else funding
    component = StandbyFacilityComponent(terms)
    policy = RecordingPolicy(_on(actions))
    record = run(
        institution,
        [*extra, component],
        policy,
        terms,
        path=None if path is None else path(institution),
    )
    return record, component, policy, institution


def _terms(policy: RecordingPolicy, day: int) -> dict[str, object]:
    observation = next(o for o in policy.observations if o.day == day)
    return dict(observation.terms["standby"])


def _actions(record: PathRecord, day: int) -> list[tuple[str, bool, str]]:
    return [(a.kind, a.accepted, a.reason) for a in record.actions if a.day == day]


def _obligations(record: PathRecord, kind: ObligationKind) -> list[ObligationRecord]:
    return [r for r in record.obligations if r.obligation.kind is kind]


def _daily(record: PathRecord, day: int) -> tuple[float, float]:
    summary = next(d for d in record.daily if d.day == day)
    return summary.free_cash, summary.nav


# Draws and the collateral condition -----------------------------------------------------


def test_draw_at_the_limit_with_exactly_sufficient_collateral() -> None:
    record, _, policy, opened = _scenario({2: [draw_standby(5.0, [("T2", 5.0 / 0.93)])]})
    assert record.status is PathStatus.VALID
    assert _actions(record, 2) == [("draw_standby", True, "")]
    assert _daily(record, 1) == (10.0, 100.0)
    free_cash, nav_2 = _daily(record, 2)
    assert free_cash == pytest.approx(10.0 + 5.0, abs=TOLERANCE)
    assert nav_2 == pytest.approx(100.0, abs=TOLERANCE)
    assert all(abs(day.nav - 100.0) <= TOLERANCE for day in record.daily)
    terms = _terms(policy, 3)
    assert terms["drawn"] == pytest.approx(5.0, abs=TOLERANCE)
    assert terms["available"] == pytest.approx(0.0, abs=TOLERANCE)
    assert terms["collateral"] == pytest.approx(5.0 / 0.93 * (1.0 - H_T), abs=TOLERANCE)
    assert terms["secured_amount_pro_forma"] == pytest.approx(5.0, abs=TOLERANCE)
    assert terms["deficit_called"] == 0.0
    state = opened.state
    assert state.inventory.at("T2", STANDBY_POOL) == pytest.approx(5.0 / 0.93, abs=TOLERANCE)
    assert state.inventory.free("T2") == pytest.approx(24.0 - 5.0 / 0.93, abs=TOLERANCE)
    assert state.ledger.balance(DRAWN) == pytest.approx(5.0, abs=TOLERANCE)
    assert not _obligations(record, ObligationKind.STANDBY_DEFICIT_CASH)
    assert not _obligations(record, ObligationKind.STANDBY_PRINCIPAL)


def test_draws_beyond_the_limit_are_rejected_jointly() -> None:
    record, _, _, opened = _scenario(
        {
            2: [draw_standby(5.0 + 1e-6, [("T2", 6.0)])],
            3: [draw_standby(3.0, [("T2", 4.0)]), draw_standby(2.5, [("T5", 3.0)])],
        }
    )
    assert record.status is PathStatus.VALID
    [(_, accepted, reason)] = _actions(record, 2)
    assert not accepted and "exceeds the available limit 5.0" in reason
    day3 = _actions(record, 3)
    assert day3[0] == ("draw_standby", True, "")
    assert not day3[1][1] and "exceeds the available limit 2.0" in day3[1][2]
    assert opened.state.ledger.balance(DRAWN) == pytest.approx(3.0, abs=TOLERANCE)


def test_equity_counts_at_most_half_the_amount_drawn() -> None:
    exact = [("EQ", 1.0 / 75.0), ("T2", 1.0 / 0.93)]
    short = [("EQ", 0.04), ("T2", 0.9 / 0.93)]
    record, _, policy, _ = _scenario({2: [draw_standby(2.0, short)], 3: [draw_standby(2.0, exact)]})
    [(_, accepted, reason)] = _actions(record, 2)
    assert not accepted
    assert reason.startswith("eligible_collateral_delivered: the collateral does not cover")
    gap = 2.0 - 0.9 - min(0.04 * 100.0 * (1.0 - H_E), 0.5 * 2.0)
    assert f"short by {gap!r}"[:16] in reason
    assert _actions(record, 3) == [("draw_standby", True, "")]
    terms = _terms(policy, 4)
    assert terms["equity_cap"] == pytest.approx(0.5 * 2.0, abs=TOLERANCE)
    assert terms["collateral"] == pytest.approx(1.0 + 1.0, abs=TOLERANCE)
    assert terms["excess"] == pytest.approx(0.0, abs=TOLERANCE)


def test_a_request_without_enough_collateral_is_rejected_and_the_commitment_continues() -> None:
    record, _, policy, _ = _scenario(
        {
            2: [draw_standby(1.0, [("T2", 1.0)])],
            3: [draw_standby(1.0, [("T2", 1.0 / 0.93)])],
        }
    )
    [(_, accepted, reason)] = _actions(record, 2)
    assert not accepted
    assert "eligible_collateral_delivered" in reason
    short = float(reason.rsplit("short by ", 1)[1])
    assert short == pytest.approx(1.0 - 1.0 * (1.0 - H_T), abs=TOLERANCE)
    assert _terms(policy, 3)["commitment_in_force"] is True
    assert _actions(record, 3) == [("draw_standby", True, "")]
    assert record.status is PathStatus.VALID


def test_ineligible_and_unheld_collateral_is_refused() -> None:
    record, _, _, _ = _scenario(
        {
            2: [
                draw_standby(1.0, [("NOT_A_LINE", 2.0)]),
                pledge(STANDBY_POOL, [("NOT_A_LINE", 1.0)]),
                release(STANDBY_POOL, [("T5", 1.0)]),
                release(STANDBY_POOL, cash=0.5),
                repay_standby(0.5),
                draw_standby(1.0, [("T2", 50.0)]),
            ]
        }
    )
    outcomes = _actions(record, 2)
    assert [accepted for _, accepted, _ in outcomes] == [False] * 6
    assert "NOT_A_LINE is not eligible" in outcomes[0][2]
    assert "NOT_A_LINE is not eligible" in outcomes[1][2]
    assert "does not hold the quantity released of T5" in outcomes[2][2]
    assert "exceeds the 0.0 held" in outcomes[3][2]
    assert "exceeds the 0.0 drawn that would otherwise roll" in outcomes[4][2]
    assert "jointly need more of T2" in outcomes[5][2]
    assert record.status is PathStatus.VALID


def test_pledges_and_releases_move_collateral_without_changing_nav() -> None:
    record, _, policy, opened = _scenario(
        {
            2: [pledge(STANDBY_POOL, [("T5", 3.0), ("EQ", 0.01)])],
            3: [release(STANDBY_POOL, [("T5", 1.0)])],
            4: [draw_standby(1.0), release(STANDBY_POOL, [("EQ", 0.01)])],
            5: [release(STANDBY_POOL, [("T5", 2.0 - 1.0 / 0.93)])],
            6: [release(STANDBY_POOL, [("T5", 1e-3)])],
        }
    )
    assert record.status is PathStatus.VALID
    assert [a for _, a, _ in _actions(record, 4)] == [True, True]
    assert [a for _, a, _ in _actions(record, 5)] == [True]
    [(_, accepted, reason)] = _actions(record, 6)
    assert not accepted and "exceeds the excess" in reason
    # With nothing drawn the equity cap is zero: equity counts nothing.
    assert _terms(policy, 3)["collateral"] == pytest.approx(3.0 * (1.0 - H_T), abs=TOLERANCE)
    assert _terms(policy, 3)["equity_cap"] == 0.0
    assert _terms(policy, 4)["excess"] == pytest.approx(2.0 * (1.0 - H_T), abs=TOLERANCE)
    assert _terms(policy, 6)["excess"] == pytest.approx(0.0, abs=TOLERANCE)
    state = opened.state
    assert state.inventory.at("T5", STANDBY_POOL) == pytest.approx(1.0 / 0.93, abs=TOLERANCE)
    assert state.inventory.free("EQ") == pytest.approx(0.4, abs=TOLERANCE)
    assert all(abs(day.nav - 100.0) <= TOLERANCE for day in record.daily)
    # Released securities are free from the next business day.
    assert policy.observations[3].quantity("T5", FREE) == pytest.approx(13.0, abs=TOLERANCE)


# Conditions -----------------------------------------------------------------------------


def _covenant_config(fraction: float) -> FundConfig:
    return config_with(plain_config(), {"standby.min_nav_fraction": fraction})


def test_nav_below_the_covenant_ends_the_commitment_and_the_draw_is_due_next_day() -> None:
    config = _covenant_config(0.96)
    pool = 2.0 / 0.93
    record, component, policy, opened = _scenario(
        {
            2: [draw_standby(2.0, [("T2", pool)])],
            3: [draw_standby(1.0, [("T2", 2.0)])],
            4: [release(STANDBY_POOL, [("T2", pool)])],
        },
        config=config,
        path=lambda o: shocked(o, 2, equity_factor=0.5),
    )
    assert record.status is PathStatus.VALID
    nav_2 = 100.0 + (40.0 - 30.0) * (0.5 - 1.0)
    assert _daily(record, 2)[1] == pytest.approx(nav_2, abs=TOLERANCE)
    terms = _terms(policy, 3)
    assert terms["commitment_in_force"] is False
    assert terms["commitment_ended_day"] == 3
    assert terms["commitment_end_reason"] == "nav_floor"
    assert terms["principal_due_day"] == 4
    assert terms["available"] == 0.0
    [(_, accepted, reason)] = _actions(record, 3)
    assert not accepted
    assert reason.startswith("the standby commitment ended on day 3 (nav_floor)")
    assert f"{nav_2!r} at the close of day 2 is below" in reason
    notice = next(
        n for n in policy.observations[3].notices if n.subject == STANDBY_COMMITMENT_ENDED
    )
    assert (notice.day, notice.position, notice.value) == (
        3,
        EventPosition.NOTIFICATIONS,
        (3, 4, "nav_floor"),
    )
    [principal] = _obligations(record, ObligationKind.STANDBY_PRINCIPAL)
    assert principal.obligation.day == 4
    assert principal.obligation.counterparty == LENDER
    assert principal.obligation.amount == pytest.approx(2.0, abs=TOLERANCE)
    assert principal.status is ObligationStatus.PAID
    assert principal.resolved == Moment(4, EventPosition.SECURED_FUNDING_PAYMENTS)
    assert _daily(record, 3)[0] == pytest.approx(12.0, abs=TOLERANCE)
    assert _daily(record, 4)[0] == pytest.approx(10.0, abs=TOLERANCE)
    assert _actions(record, 4) == [("release_standby", True, "")]
    assert opened.state.ledger.balance(DRAWN) == 0.0
    assert opened.state.inventory.free("T2") == pytest.approx(24.0, abs=TOLERANCE)
    assert _terms(policy, 10)["commitment_in_force"] is False
    commitment = component.as_record()["commitment"]
    assert isinstance(commitment, dict)
    assert (commitment["ended_day"], commitment["reason"], commitment["principal_due_day"]) == (
        3,
        "nav_floor",
        4,
    )
    assert reason.endswith(f": {commitment['detail']}")


def test_the_reference_covenant_holds_at_the_same_nav() -> None:
    record, _, policy, _ = _scenario(
        {3: [draw_standby(1.0, [("T2", 2.0)])]},
        path=lambda o: shocked(o, 2, equity_factor=0.5),
    )
    assert _terms(policy, 3)["commitment_in_force"] is True
    assert _actions(record, 3) == [("draw_standby", True, "")]


def _context(
    opened: OpenedInstitution,
    day: int,
    position: EventPosition,
    book: ObligationBook,
) -> StepContext:
    state = opened.state
    return StepContext(
        state=state,
        day=day,
        date=state.grid.date_of(day),
        position=position,
        prior_close=flat(open_plain_funding())[day - 1],
        today=None,
        book=book,
        calendar=state.calendar,
        grid=state.grid,
        sink=RecordSink(False),
        post_failure=False,
        journal=Journal(),
    )


def _overdue_book(counterparty: str, status: ObligationStatus | None) -> ObligationBook:
    book = ObligationBook()
    obligation: Obligation = (
        principal_repaid("lender.d3", 3, "overnight", 1.0, ObligationKind.OVERNIGHT_REPO)
        if counterparty == LENDER
        else variation_margin("dealer.d3", 3, counterparty, 1.0)
    )
    book.add(obligation, Moment(3, EventPosition.NOTIFICATIONS))
    if status is ObligationStatus.FAILED:
        book.mark_failed(obligation.identifier, obligation.moment)
    return book


def _ran_plain() -> OpenedInstitution:
    opened = open_plain_funding()
    run(opened, funding=conditions())
    return opened


@pytest.mark.parametrize(
    ("counterparty", "status", "failed"),
    [
        (LENDER, ObligationStatus.FAILED, "nothing_overdue_to_lender,no_obligation_past_deadline"),
        (LENDER, None, "nothing_overdue_to_lender,no_obligation_past_deadline"),
        ("dealer_a", None, "no_obligation_past_deadline"),
    ],
)
def test_a_draw_is_refused_while_an_obligation_is_overdue(
    counterparty: str, status: ObligationStatus | None, failed: str
) -> None:
    opened = _ran_plain()
    component = StandbyFacilityComponent(conditions())
    handler = component.action_handlers()["draw_standby"]
    context = _context(opened, 5, EventPosition.DECISION, _overdue_book(counterparty, status))
    validation = handler.validate(draw_standby(1.0, [("T2", 2.0)]), context)
    assert not validation.accepted
    assert validation.reason.startswith(f"the standby commitment ended on day 5 ({failed})")
    assert "d3" in validation.reason
    assert not component.commitment_in_force(5)
    assert component.as_record()["commitment"] == {
        "ended_day": 5,
        "reason": failed,
        "detail": validation.reason.split("): ", 1)[1],
        "principal_due_day": 6,
    }
    [notice] = context.journal.notices
    assert notice.value == (5, 6, failed)


def test_a_draw_is_refused_after_a_liquidity_failure() -> None:
    opened = open_plain_funding()
    record = run(
        opened,
        [InjectingComponent([(2, variation_margin("vm", 2, "dealer_a", 11.0))])],
        funding=conditions(),
    )
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    component = StandbyFacilityComponent(conditions())
    handler = component.action_handlers()["draw_standby"]
    context = _context(opened, 5, EventPosition.DECISION, ObligationBook())
    validation = handler.validate(draw_standby(1.0, [("T2", 2.0)]), context)
    assert not validation.accepted
    assert "(no_liquidity_failure)" in validation.reason
    assert "liquidity failure on day 2" in validation.reason


@pytest.mark.parametrize(
    "position",
    [EventPosition.NOTIFICATIONS, EventPosition.DRAWS, EventPosition.SECURITIES_DEADLINE],
)
def test_a_draw_requested_after_the_cut_off_is_refused(position: EventPosition) -> None:
    opened = _ran_plain()
    component = StandbyFacilityComponent(conditions())
    handler = component.action_handlers()["draw_standby"]
    validation = handler.validate(
        draw_standby(1.0, [("T2", 2.0)]), _context(opened, 5, position, ObligationBook())
    )
    assert not validation.accepted
    assert validation.reason.startswith("a standby draw is requested by the cut-off")
    assert component.commitment_in_force(5)
    at_cut_off = handler.validate(
        draw_standby(1.0, [("T2", 2.0)]),
        _context(opened, 5, EventPosition.DECISION, ObligationBook()),
    )
    assert at_cut_off.accepted
    assert isinstance(DrawStandby(1.0), DrawStandby)


def test_the_commitment_expires_at_its_end_date() -> None:
    config = config_with(
        plain_config(),
        {"standby.commitment_end": "2026-01-15", "standby.commitment_fee_rate": FEE},
    )
    record, _, policy, opened = _scenario(
        {
            9: [draw_standby(2.0, [("T2", 3.0)])],
            10: [draw_standby(1.0, [("T2", 2.0)])],
            11: [draw_standby(1.0, [("T2", 2.0)])],
        },
        config=config,
    )
    assert record.status is PathStatus.VALID
    assert _actions(record, 10) == [("draw_standby", True, "")]
    [(_, accepted, reason)] = _actions(record, 11)
    assert not accepted and "(expired)" in reason
    terms = _terms(policy, 11)
    assert (terms["commitment_ended_day"], terms["principal_due_day"]) == (11, 11)
    [principal] = _obligations(record, ObligationKind.STANDBY_PRINCIPAL)
    assert principal.obligation.day == 11
    assert principal.obligation.amount == pytest.approx(3.0, abs=TOLERANCE)
    assert principal.status is ObligationStatus.PAID
    # Fee to the end date only: undrawn 5 over [12-31, 01-14), 3 over [01-14, 01-15).
    [fee] = _obligations(record, ObligationKind.COMMITMENT_FEE)
    assert fee.obligation.day == 21
    assert fee.obligation.amount == pytest.approx(FEE / 360.0 * (5 * 14 + 3 * 1), abs=1e-12)
    assert opened.state.ledger.balance(FEE_ACCOUNT) == pytest.approx(0.0, abs=1e-15)


# Repayment ------------------------------------------------------------------------------


def test_repayment_settles_at_the_secured_funding_payments_and_releases_its_excess() -> None:
    pool = 3.0 / 0.93
    record, _, policy, opened = _scenario(
        {
            2: [draw_standby(3.0, [("T2", pool)])],
            3: [repay_standby(1.0, [("T2", 1.0 / 0.93 + 1e-3)])],
            4: [repay_standby(1.0, [("T2", 1.0 / 0.93)])],
            5: [repay_standby(2.0 + 1e-6), repay_standby(1.6), repay_standby(0.5)],
        }
    )
    assert record.status is PathStatus.VALID
    [(_, accepted, reason)] = _actions(record, 3)
    assert not accepted and "exceeds the excess the repayment creates" in reason
    short = float(reason.rsplit("short by ", 1)[1])
    assert short == pytest.approx(1e-3 * (1.0 - H_T), abs=TOLERANCE)
    assert _actions(record, 4) == [("repay_standby", True, "")]
    outcomes = _actions(record, 5)
    assert [a for _, a, _ in outcomes] == [False, True, False]
    assert "exceeds the 2.0 drawn that would otherwise roll" in outcomes[0][2]
    left = float(outcomes[2][2].split("exceeds the ", 1)[1].split(" ", 1)[0])
    assert left == pytest.approx(3.0 - 1.0 - 1.6, abs=TOLERANCE)
    repaid = _obligations(record, ObligationKind.STANDBY_PRINCIPAL)
    assert [(r.obligation.day, r.obligation.amount) for r in repaid] == [(4, 1.0), (5, 1.6)]
    assert all(
        r.resolved == Moment(r.obligation.day, EventPosition.SECURED_FUNDING_PAYMENTS)
        and r.status is ObligationStatus.PAID
        for r in repaid
    )
    assert _daily(record, 4)[0] == pytest.approx(13.0 - 1.0, abs=TOLERANCE)
    assert _daily(record, 5)[0] == pytest.approx(12.0 - 1.6, abs=TOLERANCE)
    assert opened.state.ledger.balance(DRAWN) == pytest.approx(0.4, abs=TOLERANCE)
    # Released at the securities deadline of day 4, free from day 5.
    assert policy.observations[4].quantity("T2", STANDBY_POOL) == pytest.approx(
        2.0 / 0.93, abs=TOLERANCE
    )
    assert opened.state.inventory.at("T2", STANDBY_POOL) == pytest.approx(2.0 / 0.93, abs=TOLERANCE)
    assert all(abs(day.nav - 100.0) <= TOLERANCE for day in record.daily)


# Commitment fee -------------------------------------------------------------------------


def test_commitment_fee_on_day_21_for_the_period_to_the_prior_month_end() -> None:
    config = config_with(plain_config(), {"standby.commitment_fee_rate": FEE})
    record, _, policy, opened = _scenario(
        {
            3: [draw_standby(2.0, [("T2", 2.0 / 0.93)])],
            8: [repay_standby(2.0, [("T2", 2.0 / 0.93)])],
        },
        config=config,
    )
    assert record.status is PathStatus.VALID
    grid = opened.state.grid
    assert (grid.date_of(3), grid.date_of(8), grid.date_of(21)) == (
        dt.date(2026, 1, 6),
        dt.date(2026, 1, 13),
        dt.date(2026, 2, 2),
    )
    [fee] = _obligations(record, ObligationKind.COMMITMENT_FEE)
    expected = FEE / 360.0 * (5.0 * 6 + 3.0 * 7 + 5.0 * 18)
    assert fee.obligation.day == 21
    assert fee.obligation.counterparty == LENDER
    assert fee.obligation.amount == pytest.approx(expected, abs=1e-12)
    assert fee.status is ObligationStatus.PAID
    assert fee.resolved == Moment(21, EventPosition.CASH_DEADLINE)
    # Accrued from 2026-01-31 to day 30 (2026-02-13) stays payable.
    after = FEE / 360.0 * 5.0 * 13
    assert opened.state.ledger.balance(FEE_ACCOUNT) == pytest.approx(after, abs=1e-12)
    total = FEE / 360.0 * (5.0 * 44 - 2.0 * 7)
    assert _daily(record, 30)[1] == pytest.approx(100.0 - total, abs=TOLERANCE)
    assert _daily(record, 21)[0] == pytest.approx(10.0 - expected, abs=TOLERANCE)
    assert _terms(policy, 2)["next_fee_payment_day"] == 21
    assert _terms(policy, 22)["next_fee_payment_day"] is None
    assert _terms(policy, 21)["fee_accrued"] == pytest.approx(
        expected + FEE / 360.0 * 5.0 * 2, abs=1e-12
    )


def test_the_fee_stops_accruing_when_a_condition_fails() -> None:
    config = config_with(_covenant_config(0.96), {"standby.commitment_fee_rate": FEE})
    record, _, _, opened = _scenario(
        {2: [draw_standby(2.0, [("T2", 2.0 / 0.93)])]},
        config=config,
        path=lambda o: shocked(o, 2, equity_factor=0.5),
    )
    assert record.status is PathStatus.VALID
    [fee] = _obligations(record, ObligationKind.COMMITMENT_FEE)
    # Undrawn 5 over [12-31, 01-05) and 3 over [01-05, 01-06); nothing from day 3.
    assert fee.obligation.amount == pytest.approx(FEE / 360.0 * (5 * 5 + 3 * 1), abs=1e-12)
    assert opened.state.ledger.balance(FEE_ACCOUNT) == pytest.approx(0.0, abs=1e-15)


def test_no_fee_with_a_zero_limit_and_no_draw() -> None:
    config = config_with(plain_config(), {"standby.commitment_fee_rate": FEE})
    record, _, policy, _ = _scenario(
        {2: [draw_standby(0.5, [("T2", 1.0)])]},
        config=config,
        funding=conditions("normal", config, standby_limit=0.0),
    )
    assert not _obligations(record, ObligationKind.COMMITMENT_FEE)
    [(_, accepted, reason)] = _actions(record, 2)
    assert not accepted and "available limit 0.0" in reason
    assert _terms(policy, 2)["limit"] == 0.0


# Standby share of the complete withdrawal of overnight funding --------------------------


@pytest.mark.parametrize(("limit", "unmet"), [(5.0, 1.0), (0.0, 6.0)])
def test_standby_funds_a_payment_to_the_lender_up_to_its_limit(limit: float, unmet: float) -> None:
    config = plain_config()
    overnight = principal_repaid(
        "overnight.d5", 5, "overnight", 16.0, ObligationKind.OVERNIGHT_REPO
    )
    record, _, _, _ = _scenario(
        {5: [draw_standby(5.0, [("T2", 5.0 / 0.93)])]},
        funding=conditions("complete_withdrawal", config, standby_limit=limit),
        extra=[InjectingComponent([(5, overnight)])],
    )
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    assert record.failure is not None
    assert record.failure.obligation == "overnight.d5"
    assert record.failure.position is EventPosition.SECURED_FUNDING_PAYMENTS
    assert record.failure.unmet_amount == pytest.approx(16.0 - 10.0 - limit, abs=TOLERANCE)
    assert record.failure.unmet_amount == pytest.approx(unmet, abs=TOLERANCE)
    assert record.failure.free_cash == pytest.approx(10.0 + limit, abs=TOLERANCE)
    assert [a for _, a, _ in _actions(record, 5)] == [limit > 0.0]


# Coverage test, deficit and cash margin -------------------------------------------------


EQUITY = 1.0 / 75.0
T2_POOL = 1.0 / 0.93


def _deficit_path(opened: OpenedInstitution) -> Sequence[MarketState]:
    return shocked(opened, 2, equity_factor=0.8)


def _deficit() -> float:
    return 2.0 - T2_POOL * 1.0 * (1.0 - H_T) - EQUITY * 100.0 * 0.8 * (1.0 - H_E)


def test_a_deficit_met_partly_in_securities_and_partly_in_cash() -> None:
    record, _, policy, opened = _scenario(
        {
            2: [draw_standby(2.0, [("EQ", EQUITY), ("T2", T2_POOL)])],
            3: [pledge(STANDBY_POOL, [("T2", 0.1 / 0.93)])],
        },
        path=_deficit_path,
    )
    assert record.status is PathStatus.VALID
    assert _deficit() == pytest.approx(0.2, abs=TOLERANCE)
    assert _terms(policy, 3)["deficit_called"] == pytest.approx(_deficit(), abs=TOLERANCE)
    [cash] = _obligations(record, ObligationKind.STANDBY_DEFICIT_CASH)
    [securities] = _obligations(record, ObligationKind.STANDBY_POOL_TOP_UP)
    assert cash.original_amount == pytest.approx(0.2, abs=TOLERANCE)
    assert cash.obligation.amount == pytest.approx(0.1, abs=TOLERANCE)
    assert cash.resolved == Moment(3, EventPosition.CASH_DEADLINE)
    assert cash.obligation.counterparty == LENDER
    assert securities.obligation.amount == pytest.approx(0.1, abs=TOLERANCE)
    assert securities.resolved == Moment(3, EventPosition.SECURITIES_TOP_UPS)
    assert securities.status is ObligationStatus.PAID
    state = opened.state
    assert state.ledger.balance(MARGIN) == pytest.approx(0.1, abs=TOLERANCE)
    assert state.inventory.at("T2", STANDBY_POOL) == pytest.approx(1.1 / 0.93, abs=TOLERANCE)
    after = _terms(policy, 4)
    assert after["collateral"] == pytest.approx(
        1.1 + 0.5 * 2.0 * 0.8 / 1.0 * 1.0 + 0.1, abs=TOLERANCE
    )
    assert after["deficit_called"] == 0.0
    assert _daily(record, 3) == pytest.approx(
        (12.0 - 0.1, 100.0 + 10.0 * (0.8 - 1.0)), abs=TOLERANCE
    )


def test_an_elected_part_not_delivered_fails_at_the_securities_window() -> None:
    record, _, _, opened = _scenario(
        {
            2: [draw_standby(2.0, [("EQ", EQUITY), ("T2", T2_POOL)])],
            3: [pledge(STANDBY_POOL, [("T2", 0.1 / 0.93)])],
        },
        path=_deficit_path,
    )
    assert record.status is PathStatus.VALID
    # The election is delivered in full from free inventory; the same pledge of an
    # unavailable quantity is rejected at the decision and the whole deficit is cash.
    record, _, _, _ = _scenario(
        {
            2: [draw_standby(2.0, [("EQ", EQUITY), ("T2", T2_POOL)])],
            3: [pledge(STANDBY_POOL, [("T2", 30.0)])],
        },
        path=_deficit_path,
    )
    [(_, accepted, reason)] = _actions(record, 3)
    assert not accepted and "jointly need more of T2" in reason
    [cash] = _obligations(record, ObligationKind.STANDBY_DEFICIT_CASH)
    assert cash.obligation.amount == pytest.approx(0.2, abs=TOLERANCE)
    assert opened.state.inventory.free("T2") > 0.0


def test_cash_margin_is_counted_at_par_released_only_as_excess_and_returned_in_full() -> None:
    record, _, policy, opened = _scenario(
        {
            2: [draw_standby(2.0, [("EQ", EQUITY), ("T2", T2_POOL)])],
            4: [release(STANDBY_POOL, cash=0.05)],
            5: [pledge(STANDBY_POOL, [("T2", 0.05 / 0.93)]), release(STANDBY_POOL, cash=0.05)],
            7: [repay_standby(2.0, [("T2", T2_POOL + 0.05 / 0.93), ("EQ", EQUITY)])],
        },
        path=_deficit_path,
    )
    assert record.status is PathStatus.VALID
    [cash] = _obligations(record, ObligationKind.STANDBY_DEFICIT_CASH)
    assert cash.obligation.amount == pytest.approx(0.2, abs=TOLERANCE)
    day4 = _terms(policy, 4)
    assert day4["cash_margin"] == pytest.approx(0.2, abs=TOLERANCE)
    assert day4["collateral"] == pytest.approx(1.0 + 0.8 + 0.2, abs=TOLERANCE)
    assert day4["deficit_called"] == 0.0
    [(_, accepted, reason)] = _actions(record, 4)
    assert not accepted and "exceeds the excess" in reason
    assert [a for _, a, _ in _actions(record, 5)] == [True, True]
    free = {day: _daily(record, day)[0] for day in range(1, 10)}
    assert free[3] == pytest.approx(12.0 - 0.2, abs=TOLERANCE)
    assert free[5] == pytest.approx(11.8, abs=TOLERANCE)
    assert free[6] == pytest.approx(11.8 + 0.05, abs=TOLERANCE)
    assert free[7] == pytest.approx(11.85 - 2.0, abs=TOLERANCE)
    assert free[8] == pytest.approx(9.85 + 0.15, abs=TOLERANCE)
    assert _terms(policy, 6)["cash_margin"] == pytest.approx(0.15, abs=TOLERANCE)
    state = opened.state
    assert state.ledger.balance(MARGIN) == 0.0
    assert state.inventory.at("T2", STANDBY_POOL) == 0.0
    assert state.inventory.free("EQ") == pytest.approx(0.4, abs=TOLERANCE)
    returned = [
        (e.day, e.position, e.amount)
        for e in state.ledger.entries
        if e.category is EntryCategory.CASH_MARGIN_RETURNED
    ]
    assert [(day, position) for day, position, _ in returned] == [
        (6, EventPosition.SECURITIES_INFLOWS),
        (8, EventPosition.SECURITIES_INFLOWS),
    ]
    assert [amount for *_, amount in returned] == pytest.approx([0.05, 0.15], abs=TOLERANCE)


def test_standby_haircuts_do_not_change_with_the_funding_regime() -> None:
    funding = conditions("severe")
    assert funding.repo_haircut_on(7) == pytest.approx(0.10)
    record, _, policy, _ = _scenario(
        {2: [draw_standby(5.0, [("T2", 5.0 / 0.93)])]}, funding=funding
    )
    assert record.status is PathStatus.VALID
    for day in (6, 7, 15):
        terms = _terms(policy, day)
        assert terms["treasury_haircut"] == H_T
        assert terms["collateral"] == pytest.approx(5.0, abs=TOLERANCE)
        assert terms["deficit_called"] == 0.0


# Reference setting ----------------------------------------------------------------------


def test_drawn_interest_across_the_four_day_gap_before_day_twelve() -> None:
    config = reference_config()
    opened = open_reference_funding()
    record, _, _, _ = _scenario(
        {11: [draw_standby(3.0, [("T2", 4.0)])]},
        config=config,
        opened=opened,
        funding=conditions("normal", config),
    )
    assert record.status is PathStatus.VALID
    path = flat(open_reference_funding())
    grid = opened.state.grid
    assert (grid.date_of(12) - grid.date_of(11)).days == 4
    rate = path[11].overnight_rate + config.standby.drawn_spread
    interest = _obligations(record, ObligationKind.STANDBY_INTEREST)
    by_day = {r.obligation.day: r for r in interest}
    assert by_day[12].obligation.amount == pytest.approx(3.0 * rate * 4 / 360.0, abs=1e-12)
    assert by_day[12].resolved == Moment(12, EventPosition.SECURED_FUNDING_PAYMENTS)
    assert by_day[13].obligation.amount == pytest.approx(
        3.0 * (path[12].overnight_rate + 0.01) * 1 / 360.0, abs=1e-12
    )
    assert all(r.status is ObligationStatus.PAID for r in interest)
    assert min(by_day) == 12


def test_cash_margin_interest_is_netted_against_standby_interest() -> None:
    config = reference_config()
    opened = open_reference_funding()
    t2 = opened.state.line_marks()["T2"].dirty_per_unit
    record, _, policy, _ = _scenario(
        {
            2: [draw_standby(2.0, [("EQ", EQUITY), ("T2", 1.0 / 0.93 / t2)])],
            4: [repay_standby(1.9)],
        },
        config=config,
        opened=opened,
        funding=conditions("normal", config),
        path=_deficit_path,
    )
    assert record.status is PathStatus.VALID
    path = _deficit_path(open_reference_funding())
    [cash] = _obligations(record, ObligationKind.STANDBY_DEFICIT_CASH)
    margin = cash.obligation.amount
    marks = policy.observations[2].line_marks
    expected = (
        2.0
        - (1.0 / 0.93 / t2) * marks["T2"].dirty_per_unit * 0.93
        - EQUITY * marks["EQ"].dirty_per_unit * 0.75
    )
    assert margin == pytest.approx(expected, abs=TOLERANCE)
    interest = {
        r.obligation.day: r.obligation.amount
        for r in _obligations(record, ObligationKind.STANDBY_INTEREST)
    }
    r3 = path[3].overnight_rate
    owed = 2.0 * (r3 + 0.01) / 360.0
    earned = margin * r3 / 360.0
    assert interest[4] == pytest.approx(owed - earned, abs=1e-12)
    # Day 5: 0.1 drawn owes less than the margin earns; the excess is paid on day 6.
    r4 = path[4].overnight_rate
    assert 5 not in interest
    received = [
        (e.day, e.position, e.amount)
        for e in opened.state.ledger.entries
        if e.category is EntryCategory.COLLATERAL_INTEREST_RECEIVED
    ]
    excess = margin * r4 / 360.0 - 0.1 * (r4 + 0.01) / 360.0
    assert received[0][:2] == (6, EventPosition.SECURITIES_INFLOWS)
    assert received[0][2] == pytest.approx(excess, abs=1e-12)


# Determinism and no lookahead -----------------------------------------------------------


def _cash_margin_actions() -> dict[int, Sequence[Action]]:
    return {
        2: [draw_standby(2.0, [("EQ", EQUITY), ("T2", T2_POOL)])],
        3: [pledge(STANDBY_POOL, [("T2", 0.05 / 0.93)])],
        7: [repay_standby(2.0, [("T2", T2_POOL), ("EQ", EQUITY)])],
    }


def test_runs_are_deterministic_and_the_component_state_is_plain_data() -> None:
    first = _scenario(_cash_margin_actions(), path=_deficit_path)
    second = _scenario(_cash_margin_actions(), path=_deficit_path)
    assert first[0].obligations == second[0].obligations
    assert first[0].daily == second[0].daily
    assert first[0].actions == second[0].actions
    exported = first[1].as_record()
    assert exported == second[1].as_record()
    assert json.loads(json.dumps(exported)) == exported
    assert [o.as_record() for o in first[2].observations] == [
        o.as_record() for o in second[2].observations
    ]


def test_standby_terms_see_nothing_after_the_decision() -> None:
    config = _covenant_config(0.96)
    calm = _scenario({}, config=config)[2]
    shocked_run = _scenario({}, config=config, path=lambda o: shocked(o, 6, equity_factor=0.5))[2]
    for day in range(1, 7):
        assert _terms(calm, day) == _terms(shocked_run, day)
    assert _terms(calm, 7)["commitment_in_force"] is True
    assert _terms(shocked_run, 7)["commitment_in_force"] is False


def test_reconciliation_items_and_the_record_of_every_day_hold() -> None:
    record, component, _, _ = _scenario(_cash_margin_actions(), path=_deficit_path)
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    assert record.reconciliation_runs == 30
    assert component.as_record()["fee_payment_days"] == [21]
    assert math.isfinite(record.daily[-1].nav)
