"""Action validation and decision policies.

``ActionValidator`` is the common validator applied to every policy: it checks proposed
actions against the observation and the contract terms and jointly against free cash and
inventory. The rule policies (no sales, waterfall, buffer, borrowed buffer) are pure
functions of the observation and the fund configuration.
"""

from marginbound.policies.buffer import (
    RULE_POLICIES,
    BorrowedBufferPolicy,
    BufferPolicy,
    buffer_target,
    rule_policy,
)
from marginbound.policies.rules import (
    AMOUNT_FLOOR,
    RELEASE_CUSHION,
    UNWIND_ORDER,
    DecisionDraft,
    Forecast,
    NoSalesPolicy,
    PolicyName,
    UncommittedForecast,
    WaterfallPolicy,
    margin_receipts,
    pledge_order,
    unwind_order,
)
from marginbound.policies.validator import (
    CLIP_TOLERANCE,
    VALIDATION_TOLERANCE,
    ActionRule,
    ActionValidator,
    Bound,
    CheckedAction,
    Clip,
    ContractRules,
    DecisionValidation,
    DecisionView,
    LenderDues,
    RuleResult,
    StandbyStatus,
    ValidatedAction,
    ValidatedPolicy,
    apply_unwind_proceeds,
    contract_rules,
    unwind_edges,
)

__all__ = [
    "AMOUNT_FLOOR",
    "CLIP_TOLERANCE",
    "RELEASE_CUSHION",
    "RULE_POLICIES",
    "UNWIND_ORDER",
    "VALIDATION_TOLERANCE",
    "ActionRule",
    "ActionValidator",
    "BorrowedBufferPolicy",
    "Bound",
    "BufferPolicy",
    "CheckedAction",
    "Clip",
    "ContractRules",
    "DecisionDraft",
    "DecisionValidation",
    "DecisionView",
    "Forecast",
    "LenderDues",
    "NoSalesPolicy",
    "PolicyName",
    "RuleResult",
    "StandbyStatus",
    "UncommittedForecast",
    "ValidatedAction",
    "ValidatedPolicy",
    "WaterfallPolicy",
    "apply_unwind_proceeds",
    "buffer_target",
    "contract_rules",
    "margin_receipts",
    "pledge_order",
    "rule_policy",
    "unwind_edges",
    "unwind_order",
]
