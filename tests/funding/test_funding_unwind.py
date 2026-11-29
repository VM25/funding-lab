"""Unwind of pledged repo collateral: the acceptance test, the application of proceeds at
settlement and the contract options that shape both.

Plain setting (notes at 1.00 per unit of face, no rates): repo principal 40.00 (overnight
16.00, term_1 12.00 maturing on day 10, term_2 12.00), pool T5 25.00 and T10 20.00, free
cash 10.00. The severe regime does not renew term_1 (notice on day 8) and sets the haircut
to 10% from day 6.

* Unwind the day before the term maturity: 25.00 of T5 and 5.00 of T10 decided on day 9.
  Acceptance at the day-10 haircut ``h = 0.10``: the first unwind repays ``12.00`` of term_1
  and prepays ``25.00 - 12.00 = 13.00`` overnight, leaving ``40 - 25 = 15.00`` secured by
  ``20 x 0.9 = 18.00``; the second prepays the last ``16 - 13 = 3.00`` and pays ``2.00``
  free, leaving ``12.00`` against ``15 x 0.9 = 13.50``. A third of 15.00 of T10 would
  leave ``12.00`` against nothing. At settlement term_1 is discharged, overnight principal
  is ``16 - 13 - 3 = 0`` and free cash ``10 + 2 = 12.00``.
* Proceeds short: 10.00 of T5 on day 9 reduces the term_1 due to ``12 - 10 = 2.00``, paid
  from cash at 6c: free cash ``10 - 2 = 8.00``.
* Maturing term tranche: the same 25.00 decided on day 8 settles on day 9, when term_1 is
  not due: ``16.00`` prepays overnight and ``9.00`` is free cash, leaving ``24.00`` against
  ``18.00``: rejected, short ``6.00``.
* Settlement-day haircut: 19.00 of T5 leaves ``24.00`` secured by ``26 (1 - h)``: accepted
  for settlement on day 5 (``h = 0.05``, 24.70), rejected on day 6 (``h = 0.10``, 23.40).
* Reference setting, sale across the coupon date: 5.00 of T5 sold free and 5.00 unwound on
  day 9 settle on day 10, the coupon date: each sale's proceeds are
  ``q (D_9 - C P_T(t_9, pay)) / 100``, each coupon receivable ``q C P_T(t_9, pay) / 100``;
  on day 10 the coupon on the whole line is received once, ``face x C / 100``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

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
)
from simulation_testing import repo_deficit_cash

from marginbound.config.schema import CostLevel, FundConfig, UnwindApplication
from marginbound.funding.actions import (
    RELEASE_REPO,
    ReleaseRepo,
    release,
    resource_claim,
    sell,
)
from marginbound.funding.collateral import close_unit_value, interest
from marginbound.funding.regimes import FundingConditions
from marginbound.funding.sales import SalesComponent
from marginbound.funding.saleterms import SaleTermsError, sale_cost_in_force
from marginbound.funding.unwind import (
    UnwindAssessment,
    allocate_proceeds,
    assess_unwind,
    due_kinds_in_scope,
    overnight_tranches,
)
from marginbound.institution.accounts import Account, AccountType
from marginbound.institution.inventory import REPO_POOL
from marginbound.institution.ledger import EntryCategory
from marginbound.institution.opening import OpenedInstitution
from marginbound.institution.postings import accrue_funding_cost
from marginbound.institution.revaluation import receive_coupons, revalue
from marginbound.instruments.treasury import PRICE_BASIS
from marginbound.simulation import (
    Action,
    ActionHandler,
    Component,
    Obligation,
    ObligationForm,
    ObligationKind,
    ObligationRecord,
    ObligationStatus,
    Observation,
    PathRecord,
    PathStatus,
    SettlementLeg,
    StepContext,
    Validation,
)
from marginbound.simulation.components import PendingChange
from marginbound.simulation.policy import TermValue

OPENING_CASH = 10.0
OVERNIGHT = 16.0
TERM = 12.0
MATURITY = 10


# Lender obligations, interest legs before principal legs ---------------------------------


def _leg(
    category: EntryCategory, kind: AccountType, key: str | None, amount: float
) -> SettlementLeg:
    return SettlementLeg(category, Account(kind, key), amount)


def term_repo(day: int, tranche: str, principal: float, interest_due: float = 0.0) -> Obligation:
    legs = []
    if interest_due > 0.0:
        legs.append(
            _leg(
                EntryCategory.REPO_INTEREST_PAID,
                AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE,
                tranche,
                interest_due,
            )
        )
    if principal > 0.0:
        legs.append(
            _leg(
                EntryCategory.REPO_PRINCIPAL_REPAID, AccountType.REPO_PRINCIPAL, tranche, principal
            )
        )
    return Obligation(
        f"repo.term_repo.d{day}.{tranche}",
        day,
        ObligationKind.TERM_REPO,
        LENDER,
        principal + interest_due,
        ObligationForm.CASH,
        tranche,
        tuple(legs),
    )


def overnight_repo(day: int, interest_due: float, principal: float) -> Obligation:
    legs = (
        _leg(
            EntryCategory.REPO_INTEREST_PAID,
            AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE,
            "overnight",
            interest_due,
        ),
        _leg(
            EntryCategory.REPO_PRINCIPAL_REPAID, AccountType.REPO_PRINCIPAL, "overnight", principal
        ),
    )
    return Obligation(
        f"repo.overnight_repo.d{day}",
        day,
        ObligationKind.OVERNIGHT_REPO,
        LENDER,
        interest_due + principal,
        ObligationForm.CASH,
        "overnight",
        legs,
    )


def standby_interest(day: int, amount: float) -> Obligation:
    leg = _leg(
        EntryCategory.STANDBY_INTEREST_PAID,
        AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE,
        "standby",
        amount,
    )
    return Obligation(
        f"standby.standby_interest.d{day}",
        day,
        ObligationKind.STANDBY_INTEREST,
        LENDER,
        amount,
        ObligationForm.CASH,
        "standby",
        (leg,),
    )


class LenderStub(Component):
    """Accrues given interest at the open and notifies given lender obligations."""

    def __init__(
        self,
        obligations: Sequence[tuple[int, Obligation]] = (),
        accruals: Sequence[tuple[int, str, float]] = (),
    ) -> None:
        super().__init__("lender_stub")
        self.obligations = tuple(obligations)
        self.accruals = tuple(accruals)

    def open(self, context: StepContext) -> None:
        for day, contract, amount in self.accruals:
            if day == context.day:
                context.post(accrue_funding_cost(context.day, context.position, contract, amount))

    def notifications(self, context: StepContext) -> None:
        for day, obligation in self.obligations:
            if day == context.day:
                context.add_obligation(obligation)


class AssessmentProbe(Component):
    """Assesses an unwind at the decision of a day, before the policy decides."""

    def __init__(self, day: int, line: str, quantity: float, funding: FundingConditions) -> None:
        super().__init__("assessment_probe")
        self.day, self.line, self.quantity, self.funding = day, line, quantity, funding
        self.assessment: UnwindAssessment | None = None

    def terms_in_force(self, context: StepContext) -> Mapping[str, TermValue]:
        if context.day == self.day:
            config = context.state.configuration
            settlement = context.day + config.repo.unwind_settlement_lag_days
            self.assessment = assess_unwind(
                context,
                self.line,
                self.quantity,
                cost=sale_cost_in_force(
                    config.sales, self.funding.liquidation_cost_on(context.day)
                ),
                haircut=self.funding.repo_haircut_on(settlement),
                deficit_haircut=self.funding.repo_haircut_on(context.day),
            )
        return {}


class _RecordedRelease:
    """Records a repo release as a pending change; moves nothing."""

    def validate(self, action: Action, context: StepContext) -> Validation:
        assert isinstance(action, ReleaseRepo)
        for item in action.securities:
            context.pending.record(
                PendingChange(RELEASE_REPO, REPO_POOL, item.line, -item.quantity)
            )
        return Validation.accept(resource_claim(action))

    def accept(self, action: Action, context: StepContext) -> None:
        return None


class ReleaseRecorder(Component):
    """Registers the release handler above."""

    def __init__(self) -> None:
        super().__init__("release_recorder")

    def action_handlers(self) -> Mapping[str, ActionHandler]:
        return {RELEASE_REPO: _RecordedRelease()}


# Running --------------------------------------------------------------------------------


def _policy(by_day: Mapping[int, Sequence[Action]]) -> RecordingPolicy:
    def decide(observation: Observation) -> Sequence[Action]:
        return tuple(by_day.get(observation.day, ()))

    return RecordingPolicy(decide)


def _run(
    by_day: Mapping[int, Sequence[Action]],
    *,
    regime: str = "severe",
    config: FundConfig | None = None,
    extra: Sequence[Component] = (),
    reference: bool = False,
) -> tuple[OpenedInstitution, PathRecord, RecordingPolicy]:
    opened = open_reference_funding(config) if reference else open_plain_funding(config)
    funding = conditions(regime, opened.state.configuration)
    policy = _policy(by_day)
    record = run(opened, [*extra, SalesComponent(funding)], policy, funding)
    return opened, record, policy


def _maturing() -> LenderStub:
    """The term_1 maturity of day 10: principal 12.00, no interest in the plain setting."""
    return LenderStub([(MATURITY, term_repo(MATURITY, "term_1", TERM))])


def _balance(opened: OpenedInstitution, kind: AccountType, key: str | None = None) -> float:
    return opened.state.ledger.balance(Account(kind, key))


def _accepted(record: PathRecord, day: int) -> list[bool]:
    return [a.accepted for a in record.actions if a.day == day]


def _reasons(record: PathRecord, day: int) -> list[str]:
    return [a.reason for a in record.actions if a.day == day]


def _obligation(record: PathRecord, identifier: str) -> ObligationRecord:
    for item in record.obligations:
        if item.obligation.identifier == identifier:
            return item
    raise KeyError(identifier)


# Hand cases, plain ----------------------------------------------------------------------


def test_unwind_the_day_before_a_term_maturity() -> None:
    first, second, third = 25.0, 5.0, 15.0
    days = {
        9: [
            sell("T5", first, REPO_POOL),
            sell("T10", second, REPO_POOL),
            sell("T10", third, REPO_POOL),
        ]
    }
    opened, record, _ = _run(days, extra=[_maturing()])
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    assert _accepted(record, 9) == [True, True, False]
    assert "short by 12.000000" in _reasons(record, 9)[2]
    # Settlement on day 10: term_1 repaid, overnight prepaid in full, remainder free.
    item = _obligation(record, "repo.term_repo.d10.term_1")
    assert item.status is ObligationStatus.PAID and item.discharged
    net = first + second
    prepaid = min(net - TERM, OVERNIGHT)
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "term_1") == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(
        OVERNIGHT - prepaid, abs=TOLERANCE
    )
    day10 = record.daily[MATURITY - 1]
    assert day10.free_cash == pytest.approx(OPENING_CASH + net - TERM - prepaid, abs=TOLERANCE)
    assert all(abs(day.nav - 100.0) <= TOLERANCE for day in record.daily)
    state = opened.state
    assert state.inventory.at("T5", REPO_POOL) == pytest.approx(25.0 - first)
    assert state.inventory.at("T10", REPO_POOL) == pytest.approx(20.0 - second)
    for line in ("T5", "T10"):
        assert _balance(opened, AccountType.SALE_RECEIVABLE, line) == pytest.approx(
            0.0, abs=TOLERANCE
        )
    # Coverage on day 10 holds: the remaining pool at 10% against term_2.
    pool = state.inventory.at("T10", REPO_POOL) * (1.0 - 0.10)
    assert pool >= _balance(opened, AccountType.REPO_PRINCIPAL, "term_2") == TERM
    remainders = [e for e in state.ledger.entries if e.category is EntryCategory.UNWIND_REMAINDER]
    assert [e.amount for e in remainders] == pytest.approx([net - TERM - OVERNIGHT])


def test_unwind_proceeds_short_of_the_maturing_tranche() -> None:
    quantity = 10.0
    opened, record, _ = _run({9: [sell("T5", quantity, REPO_POOL)]}, extra=[_maturing()])
    assert record.status is PathStatus.VALID
    assert _accepted(record, 9) == [True]
    item = _obligation(record, "repo.term_repo.d10.term_1")
    assert item.status is ObligationStatus.PAID
    assert not item.discharged
    assert item.reductions == 1
    assert item.original_amount == TERM
    assert item.obligation.amount == pytest.approx(TERM - quantity)
    day10 = record.daily[MATURITY - 1]
    assert day10.free_cash == pytest.approx(OPENING_CASH - (TERM - quantity), abs=TOLERANCE)
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "term_1") == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(OVERNIGHT)


def test_unwind_against_a_maturing_tranche_is_decided_the_day_before() -> None:
    days = {8: [sell("T5", 25.0, REPO_POOL)], 9: [sell("T5", 25.0, REPO_POOL)]}
    _, record, _ = _run(days, extra=[_maturing()])
    assert _accepted(record, 8) == [False]
    secured = 40.0 - OVERNIGHT
    collateral = 20.0 * (1.0 - 0.10)
    assert f"short by {secured - collateral:.6f}" in _reasons(record, 8)[0]
    assert _accepted(record, 9) == [True]


@pytest.mark.parametrize(("day", "accepted"), [(4, True), (5, False)])
def test_acceptance_uses_the_settlement_day_haircut(day: int, accepted: bool) -> None:
    quantity = 19.0
    _, record, _ = _run({day: [sell("T5", quantity, REPO_POOL)]})
    assert _accepted(record, day) == [accepted]
    if not accepted:
        haircut = 0.10
        short = (40.0 - OVERNIGHT) - (45.0 - quantity) * (1.0 - haircut)
        assert f"short by {short:.6f}" in _reasons(record, day)[0]


def test_cash_part_of_todays_deficit_counts_at_settlement() -> None:
    deficit = repo_deficit_cash("repo.deficit.d3", 3, 5.0)
    days = {3: [sell("T5", 25.0, REPO_POOL)]}
    # Without the deficit: 24.00 secured against 20 x 0.95 = 19.00.
    _, alone, _ = _run(days, regime="normal")
    assert _accepted(alone, 3) == [False]
    # With 5.00 due in cash today: 19.00 + 5.00 covers 24.00 exactly.
    opened, record, _ = _run(days, regime="normal", extra=[InjectingComponent([(3, deficit)])])
    assert _accepted(record, 3) == [True]
    assert record.status is PathStatus.VALID
    assert _balance(opened, AccountType.CASH_MARGIN_REPO_LENDER) == pytest.approx(5.0)
    assert record.daily[3].free_cash == pytest.approx(OPENING_CASH - 5.0 + (25.0 - OVERNIGHT))


def test_joint_validation_with_a_release() -> None:
    days = {3: [release(REPO_POOL, [("T10", 20.0)]), sell("T5", 10.0, REPO_POOL)]}
    _, record, _ = _run(days, regime="normal", extra=[ReleaseRecorder()])
    assert _accepted(record, 3) == [True, False]
    short = (40.0 - 10.0) - 15.0 * 0.95
    assert f"short by {short:.6f}" in _reasons(record, 3)[1]
    _, alone, _ = _run({3: [sell("T5", 10.0, REPO_POOL)]}, regime="normal")
    assert _accepted(alone, 3) == [True]


def test_unwind_rejections() -> None:
    days = {
        3: [
            sell("EQ", 0.1, REPO_POOL),
            sell("T10", 21.0, REPO_POOL),
            sell("T10", 15.0, REPO_POOL),
            sell("T10", 10.0, REPO_POOL),
        ]
    }
    opened, record, _ = _run(days, regime="normal")
    assert _accepted(record, 3) == [False, False, True, False]
    reasons = _reasons(record, 3)
    assert "not a Treasury" in reasons[0]
    assert "20.000000 is unflagged" in reasons[1]
    assert "20.000000 is unflagged" in reasons[3]
    assert opened.state.inventory.at("T10", REPO_POOL) == pytest.approx(5.0)

    config = config_with(plain_config(), {"repo.dvp_unwind_allowed": False})
    _, refused, _ = _run({3: [sell("T5", 1.0, REPO_POOL)]}, regime="normal", config=config)
    assert _accepted(refused, 3) == [False]
    assert "does not permit unwinds" in _reasons(refused, 3)[0]


# Application order and scope ------------------------------------------------------------


def _ordered(order: Sequence[str]) -> FundConfig:
    return config_with(plain_config(), {"repo.unwind_application_order": list(order)})


def test_prepayment_before_lender_dues() -> None:
    config = _ordered(("overnight_prepayment", "lender_due_today", "free_cash"))
    opened, record, _ = _run({9: [sell("T5", 25.0, REPO_POOL)]}, config=config, extra=[_maturing()])
    assert _accepted(record, 9) == [True]
    assert record.status is PathStatus.VALID
    item = _obligation(record, "repo.term_repo.d10.term_1")
    assert item.obligation.amount == pytest.approx(TERM - (25.0 - OVERNIGHT))
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert record.daily[MATURITY - 1].free_cash == pytest.approx(
        OPENING_CASH - (TERM - (25.0 - OVERNIGHT)), abs=TOLERANCE
    )


@pytest.mark.parametrize(("quantity", "accepted"), [(15.0, False), (10.0, True)])
def test_no_prepayment(quantity: float, accepted: bool) -> None:
    config = _ordered(("lender_due_today", "free_cash"))
    opened, record, _ = _run(
        {9: [sell("T5", quantity, REPO_POOL)]}, config=config, extra=[_maturing()]
    )
    assert _accepted(record, 9) == [accepted]
    paid = min(quantity, TERM)
    collateral = (45.0 - quantity) * 0.9
    if not accepted:
        assert f"short by {40.0 - paid - collateral:.6f}" in _reasons(record, 9)[0]
    else:
        assert record.daily[MATURITY - 1].free_cash == pytest.approx(OPENING_CASH - (TERM - paid))
        assert _balance(opened, AccountType.REPO_PRINCIPAL, "overnight") == OVERNIGHT


def test_proceeds_only_to_free_cash() -> None:
    config = _ordered(("free_cash",))
    _, record, _ = _run({9: [sell("T5", 5.0, REPO_POOL)]}, config=config, extra=[_maturing()])
    assert _accepted(record, 9) == [False]
    assert f"short by {40.0 - 40.0 * 0.9:.6f}" in _reasons(record, 9)[0]


def test_scope_without_repo_leaves_the_term_due_in_cash() -> None:
    config = config_with(
        plain_config(), {"repo.unwind_lender_due_scope": ["incremental", "standby"]}
    )
    assert ObligationKind.TERM_REPO not in due_kinds_in_scope(config)
    quantity = 10.0
    opened, record, _ = _run(
        {9: [sell("T5", quantity, REPO_POOL)]}, config=config, extra=[_maturing()]
    )
    assert _accepted(record, 9) == [True]
    assert record.status is PathStatus.LIQUIDITY_FAILURE
    failure = record.failure
    assert failure is not None
    assert (failure.day, failure.obligation) == (MATURITY, "repo.term_repo.d10.term_1")
    assert failure.unmet_amount == pytest.approx(TERM - OPENING_CASH, abs=TOLERANCE)
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(
        OVERNIGHT - quantity
    )


@pytest.mark.parametrize(("quantity", "cash", "overnight"), [(10.0, 10.0, 6.6), (2.0, 7.4, 12.0)])
def test_proceeds_pay_interest_then_principal_then_standby(
    quantity: float, cash: float, overnight: float
) -> None:
    # Day 4: overnight interest 0.10 and 4.00 not rolled, standby interest 0.50.
    stub = LenderStub(
        [(4, overnight_repo(4, 0.1, 4.0)), (4, standby_interest(4, 0.5))],
        [(4, "overnight", 0.1), (4, "standby", 0.5)],
    )
    opened, record, _ = _run({3: [sell("T5", quantity, REPO_POOL)]}, regime="normal", extra=[stub])
    assert _accepted(record, 3) == [True]
    assert record.status is PathStatus.VALID
    assert record.daily[3].free_cash == pytest.approx(cash, abs=TOLERANCE)
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(
        overnight, abs=TOLERANCE
    )
    applied = [
        e
        for e in opened.state.ledger.entries
        if e.day == 4 and e.category is EntryCategory.NON_CASH_SETTLEMENT
    ]
    assert applied[0].debit == Account(AccountType.ACCRUED_INTEREST_AND_FEES_PAYABLE, "overnight")
    assert applied[0].amount == pytest.approx(0.1)
    assert applied[1].debit == Account(AccountType.REPO_PRINCIPAL, "overnight")
    overnight_item = _obligation(record, "repo.overnight_repo.d4")
    assert overnight_item.discharged is (quantity >= 4.1)


def test_settlement_lag_of_two_days() -> None:
    config = config_with(
        plain_config(),
        {"repo.unwind_settlement_lag_days": 2, "repo.unwind_term_maturity_lead_days": 2},
    )
    days = {8: [sell("T5", 25.0, REPO_POOL)]}
    opened, record, policy = _run(days, config=config, extra=[_maturing()])
    assert _accepted(record, 8) == [True]
    assert record.status is PathStatus.VALID
    assert policy.observations[8].terms["sales"]["unwind_settlement_day"] == 11
    assert opened.state.inventory.at("T5", REPO_POOL) == 0.0
    assert record.daily[8].free_cash == pytest.approx(OPENING_CASH)
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "term_1") == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert _balance(opened, AccountType.REPO_PRINCIPAL, "overnight") == pytest.approx(
        OVERNIGHT - (25.0 - TERM), abs=TOLERANCE
    )


def test_allocation_and_its_errors() -> None:
    order = plain_config().repo.unwind_application_order
    split = allocate_proceeds(30.0, order, repo_dues=12.0, standby_dues=0.5, prepayment_room=16.0)
    assert (split.repo_dues, split.standby_dues, split.prepayment) == (12.0, 0.5, 16.0)
    assert split.free_cash == pytest.approx(1.5)
    assert split.repo_reduction == pytest.approx(28.0) and split.total == pytest.approx(30.0)
    with pytest.raises(SaleTermsError):
        allocate_proceeds(-1.0, order, repo_dues=0.0, standby_dues=0.0, prepayment_room=0.0)
    with pytest.raises(SaleTermsError):
        allocate_proceeds(
            1.0,
            (UnwindApplication.LENDER_DUE_TODAY,),
            repo_dues=0.0,
            standby_dues=0.0,
            prepayment_room=0.0,
        )
    assert overnight_tranches(plain_config()) == ("overnight",)


# Reference setting ----------------------------------------------------------------------


def test_projection_in_the_reference_setting() -> None:
    day, quantity = 11, 5.0
    opened = open_reference_funding()
    funding = conditions("normal", opened.state.configuration)
    probe = AssessmentProbe(day, "T5", quantity, funding)
    record = run(opened, [probe, SalesComponent(funding)], None, funding)
    assert record.status is PathStatus.VALID
    assessment = probe.assessment
    assert assessment is not None
    config = reference_config()
    grid = opened.state.grid
    start, end = grid.date_of(day), grid.date_of(day + 1)
    assert (end - start).days == 4
    check = open_reference_funding()
    path = flat(check)
    rate = path[day - 1].overnight_rate
    spreads = {t.tranche_id: t.spread for t in config.repo.tranches}
    overnight_interest = interest(OVERNIGHT, rate + spreads["overnight"], start, end)
    term_interest = interest(TERM, rate + config.repo.renewal_spread, start, end) + interest(
        TERM, rate + spreads["term_2"], start, end
    )
    projection = assessment.projection
    assert projection.settlement_day == day + 1
    assert projection.repo_secured == pytest.approx(
        40.0 + overnight_interest + term_interest, abs=TOLERANCE
    )
    assert projection.repo_dues == pytest.approx(overnight_interest, abs=TOLERANCE)
    assert projection.standby_dues == 0.0
    assert projection.prepayment_room == pytest.approx(OVERNIGHT)
    net = assessment.quote.net
    assert assessment.allocation.repo_dues == pytest.approx(overnight_interest)
    assert assessment.allocation.prepayment == pytest.approx(net - overnight_interest)
    assert assessment.coverage.requirement == pytest.approx(
        projection.repo_secured - net, abs=TOLERANCE
    )
    # Pool at the close of day 10 at the 5% haircut.
    for d in range(1, day):
        receive_coupons(check.state, d)
        revalue(check.state, path[d], d)
    state = check.state
    pool = (
        math.fsum(
            state.inventory.at(line, REPO_POOL) * close_unit_value(state.line_mark(line)) * 0.95
            for line in ("T5", "T10")
        )
        - quantity * close_unit_value(state.line_mark("T5")) * 0.95
    )
    assert assessment.coverage.collateral == pytest.approx(pool, abs=TOLERANCE)
    assert assessment.accepted
    changes = assessment.pending_changes()
    assert len(changes) == 1
    assert changes[0].secured == pytest.approx(-net)


def test_sale_across_a_coupon_date() -> None:
    quantity = 5.0
    days = {9: [sell("T5", quantity), sell("T5", quantity, REPO_POOL)]}
    opened = open_reference_funding()
    funding = conditions("normal", opened.state.configuration)
    probe = AssessmentProbe(9, "T5", quantity, funding)
    policy = _policy(days)
    record = run(opened, [probe, SalesComponent(funding)], policy, funding)
    assert record.status is PathStatus.VALID
    assert record.reconciliation_violations == 0
    assert _accepted(record, 9) == [True, True]

    # Independent marks of the closes of days 8 and 9.
    check = open_reference_funding()
    path = flat(check)
    marks: dict[int, tuple[float, float]] = {}
    for d in range(1, 10):
        revalue(check.state, path[d], d)
        context = check.state.context()
        note = check.state.portfolio.note("T5")
        pay = check.state.grid.date_of(10)
        discount = context.treasury_curve().discount_between(context.date, pay)
        marks[d] = (note.dirty_price(context), discount)
    note = check.state.portfolio.note("T5")
    coupon = note.coupon_amount
    face = opened.state.portfolio.opening_quantity("T5")

    # Acceptance at the day-8 close: proceeds exclude the day-10 coupon.
    assessment = probe.assessment
    assert assessment is not None and assessment.quote.retained
    dirty8, discount8 = marks[8]
    assert assessment.quote.gross == pytest.approx(
        quantity * (dirty8 - coupon * discount8) / PRICE_BASIS, abs=TOLERANCE
    )

    # Execution at the day-9 close.
    dirty9, discount9 = marks[9]
    gross = quantity * (dirty9 - coupon * discount9) / PRICE_BASIS
    retained = quantity * coupon * discount9 / PRICE_BASIS
    cost_rate = sale_cost_in_force(reference_config().sales, CostLevel.NORMAL).treasury_rate
    observed = policy.observations[9]
    assert observed.balance(Account(AccountType.SALE_RECEIVABLE, "T5")) == pytest.approx(
        2 * gross, abs=TOLERANCE
    )
    assert observed.balance(Account(AccountType.COUPON_RECEIVABLE, "T5")) == pytest.approx(
        2 * retained, abs=TOLERANCE
    )
    assert observed.balance(Account(AccountType.SALE_COST_PAYABLE, "T5")) == pytest.approx(
        2 * cost_rate * gross, abs=TOLERANCE
    )
    unsold = run(open_reference_funding(), [SalesComponent(funding)], None, funding)
    assert record.daily[8].nav - unsold.daily[8].nav == pytest.approx(
        -2 * cost_rate * gross, abs=TOLERANCE
    )

    # Day 10: the coupon on the whole line is received once; the receivables are settled.
    state = opened.state
    coupons = [
        e
        for e in state.ledger.entries
        if e.day == 10 and e.category is EntryCategory.COUPON_RECEIVED and e.credit.key == "T5"
    ]
    assert math.fsum(e.amount for e in coupons) == pytest.approx(
        face * coupon / PRICE_BASIS, abs=TOLERANCE
    )
    assert [e.credit.kind for e in coupons] == [
        AccountType.SECURITIES,
        AccountType.COUPON_RECEIVABLE,
        AccountType.COUPON_RECEIVABLE,
    ]
    assert state.ledger.balance(Account(AccountType.COUPON_RECEIVABLE, "T5")) == pytest.approx(
        0.0, abs=TOLERANCE
    )
    assert state.ledger.balance(Account(AccountType.SALE_RECEIVABLE, "T5")) == pytest.approx(
        0.0, abs=TOLERANCE
    )
    settled = [
        e
        for e in state.ledger.entries
        if e.day == 10 and e.category is EntryCategory.SALE_SETTLEMENT
    ]
    assert [e.amount for e in settled] == pytest.approx([gross])
    net = gross * (1.0 - cost_rate)
    assert state.ledger.balance(Account(AccountType.REPO_PRINCIPAL, "overnight")) == pytest.approx(
        OVERNIGHT - net, abs=TOLERANCE
    )
    assert state.inventory.total("T5") == pytest.approx(face - 2 * quantity, abs=TOLERANCE)
    assert [r.per_unit for r in state.coupon_records() if r.line_id == "T5"] == pytest.approx(
        [coupon / PRICE_BASIS]
    )
