"""Same-cutoff netting sensitivity of the payment rule: hand-calculated cases in the plain
setting.

Free cash is 10.00 on the flat path. ``_Payer`` owes the fund variation margin from dealer
B at the day-2 cash deadline; with netting off it arrives after every payment, with
netting on it is taken just before the variation-margin class and funds payments to the
dealers at that deadline only.
"""

from __future__ import annotations

import json

import pytest
from simulation_testing import (
    DEALER_A,
    DEALER_B,
    LENDER,
    TOLERANCE,
    InjectingComponent,
    flat,
    plain_parameters,
    reference_config,
    repo_deficit_cash,
    variation_margin,
)

from marginbound.config.schema import FundConfig
from marginbound.institution.accounts import FREE_CASH, Account, AccountType
from marginbound.institution.ledger import Entry, EntryCategory
from marginbound.institution.opening import OpenedInstitution, open_institution
from marginbound.institution.positions import EventPosition
from marginbound.simulation import (
    Component,
    HoldPolicy,
    Obligation,
    ObligationForm,
    ObligationKind,
    ObligationStatus,
    PathRecord,
    PathStatus,
    RunOptions,
    SettlementLeg,
    StepContext,
    run_path,
)
from marginbound.simulation.engine import CutoffReceipts

DAY = 2
CASH_DEADLINE = EventPosition.CASH_DEADLINE


class _Payer(Component):
    """Dealer B pays the fund ``amount`` at the day-2 cash deadline."""

    def __init__(self, amount: float) -> None:
        super().__init__("payer")
        self.amount = amount
        self.received_at: list[str] = []

    def _pay(self, context: StepContext, where: str) -> None:
        if context.day != DAY or self.received_at:
            return
        context.post(
            [
                Entry(
                    day=context.day,
                    position=context.position,
                    category=EntryCategory.VARIATION_MARGIN_RECEIVED,
                    debit=FREE_CASH,
                    credit=Account(AccountType.VARIATION_MARGIN_RECEIVED, DEALER_B),
                    amount=self.amount,
                    contract="test_receipt",
                )
            ]
        )
        self.received_at.append(where)

    def receive_at_cutoff(self, context: StepContext) -> None:
        self._pay(context, "cutoff")

    def cash_receipts(self, context: StepContext) -> None:
        self._pay(context, "receipts")


def _open(netting: bool) -> OpenedInstitution:
    data = json.loads(json.dumps(reference_config().model_dump(mode="json")))
    data["margin_settlement"]["same_cutoff_netting"] = netting
    return open_institution(FundConfig.model_validate(data), plain_parameters())


def _run(opened: OpenedInstitution, *components: Component) -> PathRecord:
    return run_path(opened, flat(opened), HoldPolicy(), components, RunOptions(event_log=True))


def _cash(identifier: str, kind: ObligationKind, counterparty: str, amount: float) -> Obligation:
    """A NAV-neutral cash obligation of a class at the cash deadline of day 2."""
    return Obligation(
        identifier=identifier,
        day=DAY,
        kind=kind,
        counterparty=counterparty,
        amount=amount,
        form=ObligationForm.CASH,
        contract="test_payment",
        settlement=(
            SettlementLeg(
                EntryCategory.CASH_MARGIN_DELIVERED,
                Account(AccountType.CASH_MARGIN_STANDBY_LENDER),
                amount,
            ),
        ),
    )


def test_payer_is_a_cutoff_receiver() -> None:
    assert isinstance(_Payer(1.0), CutoffReceipts)
    assert not isinstance(InjectingComponent(), CutoffReceipts)


def test_netting_off_receipts_follow_every_payment() -> None:
    """12.00 to dealer A against 10.00: the failure, 2.00 unmet, although 6.00 is due from
    dealer B at the same deadline; it never arrives."""
    opened = _open(False)
    payer = _Payer(6.00)
    record = _run(
        opened, InjectingComponent([(DAY, variation_margin("vm_a", DAY, DEALER_A, 12.00))]), payer
    )
    assert record.failure is not None
    assert record.failure.unmet_amount == pytest.approx(2.00, abs=TOLERANCE)
    assert payer.received_at == []


def test_netting_on_receipts_fund_dealer_payments() -> None:
    """Netting on: the 6.00 is taken at the cut-off and funds the 12.00; free cash
    10.00 + 6.00 - 12.00 = 4.00; it is not received a second time."""
    opened = _open(True)
    payer = _Payer(6.00)
    record = _run(
        opened, InjectingComponent([(DAY, variation_margin("vm_a", DAY, DEALER_A, 12.00))]), payer
    )
    assert record.status is PathStatus.VALID
    assert payer.received_at == ["cutoff"]
    assert record.day(DAY).free_cash == pytest.approx(4.00, abs=TOLERANCE)
    taken = [e for e in record.events or () if e.event == "cutoff_receipts"]
    assert [e.day for e in taken] == [DAY]
    assert [e.detail["amount"] for e in taken] == pytest.approx([6.00])


def test_netting_on_unused_receipts_do_not_fund_other_payments() -> None:
    """Netting on, 3.00 to dealer A then a commitment fee of 11.00 to the lender. The
    6.00 from B funds the 3.00; the 3.00 of it left is set aside, so the fee is judged
    against 13.00 - 3.00 = 10.00 and fails with 1.00 unmet. Netting off it fails against
    7.00 with 4.00 unmet."""
    for netting, unmet in ((True, 1.00), (False, 4.00)):
        opened = _open(netting)
        injector = InjectingComponent(
            [
                (DAY, variation_margin("vm_a", DAY, DEALER_A, 3.00)),
                (DAY, _cash("fee", ObligationKind.COMMITMENT_FEE, LENDER, 11.00)),
            ]
        )
        record = _run(opened, injector, _Payer(6.00))
        assert record.failure is not None
        assert record.failure.obligation == "fee"
        assert record.failure.unmet_amount == pytest.approx(unmet, abs=TOLERANCE)


def test_netting_on_receipts_fund_collateral_interest_to_a_dealer() -> None:
    """Netting on: collateral interest of 15.00 owed to dealer A (a dealer payment of a
    later class) is funded by 10.00 of cash and the 6.00 from B: 1.00 left."""
    opened = _open(True)
    injector = InjectingComponent(
        [(DAY, _cash("interest", ObligationKind.COLLATERAL_INTEREST, DEALER_A, 15.00))]
    )
    record = _run(opened, injector, _Payer(6.00))
    assert record.status is PathStatus.VALID
    assert record.day(DAY).free_cash == pytest.approx(1.00, abs=TOLERANCE)


def test_netting_on_does_not_fund_earlier_classes() -> None:
    """A repo deficit of 11.00 (rank 9, before variation margin) fails with 1.00 unmet;
    the receipts are never taken."""
    opened = _open(True)
    payer = _Payer(6.00)
    record = _run(
        opened, InjectingComponent([(DAY, repo_deficit_cash("deficit", DAY, 11.00))]), payer
    )
    assert record.failure is not None
    assert record.failure.unmet_amount == pytest.approx(1.00, abs=TOLERANCE)
    assert payer.received_at == []


def test_netting_on_without_dealer_payments_receipts_arrive_as_usual() -> None:
    opened = _open(True)
    payer = _Payer(6.00)
    record = _run(
        opened, InjectingComponent([(DAY, repo_deficit_cash("deficit", DAY, 1.00))]), payer
    )
    assert record.status is PathStatus.VALID
    assert payer.received_at == ["receipts"]
    assert record.day(DAY).free_cash == pytest.approx(15.00, abs=TOLERANCE)
    statuses = {item.obligation.identifier: item.status for item in record.obligations}
    assert statuses["deficit"] is ObligationStatus.PAID
