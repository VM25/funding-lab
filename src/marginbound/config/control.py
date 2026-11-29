"""Right-way control configuration.

The control book is the reference with every equity forward long and every swap receiving
fixed; holdings, encumbrance, notionals and all contract terms are unchanged. Margin then
flows to the fund when equities rise or yields fall, the moves that drain the reference.
"""

from __future__ import annotations

from marginbound.config.schema import (
    EquityForward,
    ForwardPosition,
    FundConfig,
    OvernightIndexSwap,
    SwapPosition,
)

CONTROL_NAME = "control"


def right_way_control(reference: FundConfig, name: str = CONTROL_NAME) -> FundConfig:
    """Copy of the reference with forwards long, swaps receive-fixed and the given name."""
    trades: list[EquityForward | OvernightIndexSwap] = []
    for trade in reference.trades:
        match trade:
            case EquityForward():
                trades.append(trade.model_copy(update={"position": ForwardPosition.LONG}))
            case OvernightIndexSwap():
                trades.append(trade.model_copy(update={"position": SwapPosition.RECEIVE_FIXED}))
    data = reference.model_dump(mode="json")
    data["name"] = name
    data["trades"] = [trade.model_dump(mode="json") for trade in trades]
    return FundConfig.model_validate(data)
