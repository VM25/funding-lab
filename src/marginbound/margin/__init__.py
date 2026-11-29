"""Variation margin, the independent amount, fund failure, grace and termination terms.

``VariationMarginComponent`` and ``IndependentAmountComponent`` are event-engine components
of the derivatives agreements, one netting set and one agreement per dealer. Amounts are USD
millions.
"""

from marginbound.margin.independent import (
    IndependentAmountComponent,
    pledged_value,
    requirement_on,
)
from marginbound.margin.termination import (
    CLOSE_OUT_AMOUNT,
    TERMINATION,
    CloseOutBalances,
    TerminationError,
    TerminationSchedule,
    close_out_account,
    close_out_balances,
    close_out_entries,
    fixed_close_outs,
    nav_decline_triggered,
    overdue_to,
    suspends_payments,
    terminate_netting_set,
    terminated_dealers,
    terminations,
)
from marginbound.margin.variation import (
    CALL,
    CollateralInterest,
    MarginError,
    MarginTransfer,
    VariationMarginComponent,
    call_for,
    margin_transfer,
    month_key,
    month_segments,
    payment_through,
    required_balance,
    round_to_increment,
    shift_month,
)

__all__ = [
    "CALL",
    "CLOSE_OUT_AMOUNT",
    "TERMINATION",
    "CloseOutBalances",
    "CollateralInterest",
    "IndependentAmountComponent",
    "MarginError",
    "MarginTransfer",
    "TerminationError",
    "TerminationSchedule",
    "VariationMarginComponent",
    "call_for",
    "close_out_account",
    "close_out_balances",
    "close_out_entries",
    "fixed_close_outs",
    "margin_transfer",
    "month_key",
    "month_segments",
    "nav_decline_triggered",
    "overdue_to",
    "payment_through",
    "pledged_value",
    "required_balance",
    "requirement_on",
    "round_to_increment",
    "shift_month",
    "suspends_payments",
    "terminate_netting_set",
    "terminated_dealers",
    "terminations",
]
