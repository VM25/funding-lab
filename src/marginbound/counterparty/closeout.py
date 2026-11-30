"""Close-out of a defaulted dealer's netting set: the settlement amount, its branch, the
split of an unsecured claim and the credit loss and recovery of each part.

Four objects are kept distinct. ``RC_k = V_k(t_x) + U_k`` is the replacement cost of the
terminated transactions at the close-out valuation day with the unpaid amounts, signed and
positive when owed by the estate. ``R_k`` is variation margin received by the fund and
``Q_k`` variation margin posted by it, both non-negative. ``I_k`` is the independent amount:
outside the estate when it is segregated at a custodian, and part of the claim when the
dealer holds it.

Settlement amount ``N_k = RC_k - R_k + Q_k``. The branch is on ``N'_k = N_k + I_k`` with
``I_k`` the value at the default day of an independent amount held by the dealer (zero when
segregated), so every combination of inputs falls in exactly one case:

* ``N'_k <= 0``: the fund pays ``-N'_k`` in cash, in full, with no loss-given-default; a
  *return of excess margin* when ``RC_k >= 0``, a *fund payable* when ``RC_k < 0``. An
  independent amount held by the dealer is then treated as applied.
* ``N'_k > 0``: the fund has an unsecured claim ``N'_k``, split in this order into the
  independent-amount part ``min(I_k, N'_k)``, the posted-collateral part
  ``min(Q_k, N'_k - independent-amount part)`` and the replacement-cost part, the rest.
  Each part carries a credit loss ``(1 - rho_R)`` and a recovery claim ``rho_R`` of itself.
  Margin held (``R_k``) is kept by set-off.

Amounts are USD millions; the recovery rate is a decimal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from marginbound.counterparty.types import CounterpartyError


class CloseOutCase(StrEnum):
    """Case of a close-out, decided by the sign of the branch amount alone."""

    RETURN_OF_EXCESS_MARGIN = "return_of_excess_margin"
    """``N' <= 0`` and ``RC >= 0``: the fund returns margin it holds beyond the claim."""
    FUND_PAYABLE = "fund_payable"
    """``N' <= 0`` and ``RC < 0``: the fund owes the estate."""
    UNSECURED_CLAIM = "unsecured_claim"
    """``N' > 0``: the fund has an unsecured claim on the estate."""


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise CounterpartyError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _non_negative(value: float, name: str) -> float:
    number = _finite(value, name)
    if number < 0.0:
        raise CounterpartyError(f"{name} must be non-negative, got {number!r}")
    return number


def check_recovery_rate(recovery_rate: float) -> float:
    """A recovery rate in [0, 1].

    Raises:
        CounterpartyError: If it is not a finite number in [0, 1].
    """
    rate = _finite(recovery_rate, "recovery rate")
    if not 0.0 <= rate <= 1.0:
        raise CounterpartyError(f"a recovery rate is in [0, 1], got {rate!r}")
    return rate


def estate_claim(
    value: float,
    unpaid: float,
    received: float,
    posted: float,
    independent_amount: float = 0.0,
) -> float:
    """Signed claim on a defaulted dealer's estate, ``V_k - R_k + Q_k + U_k + I_k``, with
    ``I_k`` the independent amount held by the dealer (zero when segregated).

    Raises:
        CounterpartyError: If an input is not finite or a balance is negative.
    """
    return math.fsum(
        (
            _finite(value, "value"),
            _finite(unpaid, "unpaid amounts"),
            -_non_negative(received, "margin received"),
            _non_negative(posted, "margin posted"),
            _non_negative(independent_amount, "independent amount"),
        )
    )


def loss_allowance(claim: float, recovery_rate: float) -> float:
    """Loss allowance ``(1 - rho_R) max(claim, 0)`` against a signed estate claim.

    Raises:
        CounterpartyError: If the claim is not finite or the recovery rate is not in [0, 1].
    """
    rate = check_recovery_rate(recovery_rate)
    return (1.0 - rate) * max(_finite(claim, "claim"), 0.0)


@dataclass(frozen=True, slots=True)
class CloseOutSettlement:
    """Settlement of a terminated netting set at its close-out valuation.

    Attributes:
        value: ``V_k(t_x)``, value of the terminated transactions at the valuation close,
            positive for a claim of the fund.
        unpaid: ``U_k``, collateral interest accrued and unpaid to the open of the default
            day, owed to the fund less owed by it.
        received: ``R_k``, variation margin received and not returned.
        posted: ``Q_k``, variation margin posted and not returned.
        recovery_rate: ``rho_R``.
        independent_amount: ``I_k(tau)``, value at the default day of an independent amount
            held by the dealer; zero when it is segregated at a custodian.

    Raises:
        CounterpartyError: If an amount is not finite, a balance is negative or the recovery
            rate is outside [0, 1].
    """

    value: float
    unpaid: float
    received: float
    posted: float
    recovery_rate: float
    independent_amount: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.value, "value")
        _finite(self.unpaid, "unpaid amounts")
        _non_negative(self.received, "margin received")
        _non_negative(self.posted, "margin posted")
        _non_negative(self.independent_amount, "independent amount")
        check_recovery_rate(self.recovery_rate)

    @property
    def replacement_cost(self) -> float:
        """``RC_k = V_k(t_x) + U_k``."""
        return math.fsum((self.value, self.unpaid))

    @property
    def settlement_amount(self) -> float:
        """``N_k = RC_k - R_k + Q_k``; the independent amount is not part of it."""
        return math.fsum((self.value, self.unpaid, -self.received, self.posted))

    @property
    def branch_amount(self) -> float:
        """``N'_k = N_k + I_k``, the amount whose sign decides the case; ``N_k`` when the
        independent amount is segregated."""
        return math.fsum(
            (self.value, self.unpaid, -self.received, self.posted, self.independent_amount)
        )

    @property
    def case(self) -> CloseOutCase:
        """Case of the close-out."""
        if self.branch_amount > 0.0:
            return CloseOutCase.UNSECURED_CLAIM
        if self.replacement_cost >= 0.0:
            return CloseOutCase.RETURN_OF_EXCESS_MARGIN
        return CloseOutCase.FUND_PAYABLE

    @property
    def fund_payment(self) -> float:
        """Cash the fund pays, ``max(-N'_k, 0)``, in full and with no loss-given-default."""
        amount = self.branch_amount
        return -amount if amount < 0.0 else 0.0

    @property
    def claim(self) -> float:
        """Unsecured claim on the estate, ``max(N'_k, 0)``."""
        amount = self.branch_amount
        return amount if amount > 0.0 else 0.0

    @property
    def independent_amount_claim(self) -> float:
        """Independent-amount part of the claim, ``min(I_k, claim)``."""
        return min(self.independent_amount, self.claim)

    @property
    def posted_collateral_claim(self) -> float:
        """Posted-collateral part of the claim, ``min(Q_k, claim - independent-amount
        part)``."""
        return min(self.posted, self.claim - self.independent_amount_claim)

    @property
    def replacement_cost_claim(self) -> float:
        """Replacement-cost part of the claim: the claim less its other two parts."""
        return max(
            math.fsum((self.claim, -self.independent_amount_claim, -self.posted_collateral_claim)),
            0.0,
        )

    def _loss(self, part: float) -> float:
        return (1.0 - self.recovery_rate) * part

    def _recovery(self, part: float) -> float:
        return self.recovery_rate * part

    @property
    def loss_replacement_cost(self) -> float:
        """Credit loss on the replacement-cost part."""
        return self._loss(self.replacement_cost_claim)

    @property
    def loss_posted_collateral(self) -> float:
        """Credit loss on the posted-collateral part."""
        return self._loss(self.posted_collateral_claim)

    @property
    def loss_independent_amount(self) -> float:
        """Credit loss on the independent-amount part (dealer-held independent amount)."""
        return self._loss(self.independent_amount_claim)

    @property
    def credit_loss(self) -> float:
        """Total credit loss, ``(1 - rho_R) claim``."""
        return self._loss(self.claim)

    @property
    def recovery_replacement_cost(self) -> float:
        """Recovery claim on the replacement-cost part."""
        return self._recovery(self.replacement_cost_claim)

    @property
    def recovery_posted_collateral(self) -> float:
        """Recovery claim on the posted-collateral part."""
        return self._recovery(self.posted_collateral_claim)

    @property
    def recovery_independent_amount(self) -> float:
        """Recovery claim on the independent-amount part."""
        return self._recovery(self.independent_amount_claim)

    @property
    def recovery_claim(self) -> float:
        """Recovery claim carried as a receivable, ``rho_R claim``."""
        return self._recovery(self.claim)

    def as_record(self) -> dict[str, str | float]:
        """Plain-data form."""
        return {
            "case": str(self.case),
            "value": self.value,
            "unpaid": self.unpaid,
            "received": self.received,
            "posted": self.posted,
            "independent_amount": self.independent_amount,
            "recovery_rate": self.recovery_rate,
            "replacement_cost": self.replacement_cost,
            "settlement_amount": self.settlement_amount,
            "branch_amount": self.branch_amount,
            "fund_payment": self.fund_payment,
            "claim": self.claim,
            "independent_amount_claim": self.independent_amount_claim,
            "posted_collateral_claim": self.posted_collateral_claim,
            "replacement_cost_claim": self.replacement_cost_claim,
            "loss_replacement_cost": self.loss_replacement_cost,
            "loss_posted_collateral": self.loss_posted_collateral,
            "loss_independent_amount": self.loss_independent_amount,
            "credit_loss": self.credit_loss,
            "recovery_replacement_cost": self.recovery_replacement_cost,
            "recovery_posted_collateral": self.recovery_posted_collateral,
            "recovery_independent_amount": self.recovery_independent_amount,
            "recovery_claim": self.recovery_claim,
        }


def close_out_settlement(
    replacement_cost: float,
    received: float,
    posted: float,
    recovery_rate: float,
    *,
    independent_amount: float = 0.0,
) -> CloseOutSettlement:
    """Settlement for a replacement cost ``RC_k = V_k(t_x) + U_k`` given as one amount.

    Raises:
        CounterpartyError: If an input is invalid.
    """
    return CloseOutSettlement(
        value=_finite(replacement_cost, "replacement cost"),
        unpaid=0.0,
        received=received,
        posted=posted,
        recovery_rate=recovery_rate,
        independent_amount=independent_amount,
    )
