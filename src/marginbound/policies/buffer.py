"""Buffer policies: the waterfall that also restores free cash to its opening level.

Both policies raise tomorrow's projected free cash to the buffer target, tomorrow's known
obligations plus the opening free cash, after meeting today's obligations as the waterfall
does.

* Buffer: the whole shortfall against the target is raised by selling in the waterfall's
  order (free Treasuries shortest first, unwinds against tomorrow's lender dues, equities
  within the daily limit); uncommitted borrowing covers only what the sales cannot.
* Borrowed buffer: the part of the shortfall due to the restoration (beyond tomorrow's
  known obligations) is borrowed first, against free Treasuries at today's haircut; what
  borrowing cannot cover, and the shortfall against tomorrow's known obligations, are
  raised by selling. The part of the new borrowing the lender is not expected to roll at
  today's availability (none of it under the sensitivity of no uncommitted rollover beyond
  today) is added to tomorrow's obligations.

The names and meanings are those of the approximate sizing model. Amounts are USD
millions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Final

from marginbound.config.schema import FundConfig
from marginbound.policies.rules import (
    AMOUNT_FLOOR,
    DecisionDraft,
    Forecast,
    NoSalesPolicy,
    PolicyName,
    UncommittedForecast,
    WaterfallPolicy,
)
from marginbound.policies.validator import ActionValidator
from marginbound.simulation.errors import ActionError


def buffer_target(forecast: Forecast, config: FundConfig) -> float:
    """Free cash targeted for tomorrow: its known obligations plus the opening free cash."""
    return forecast.obligations + config.opening_cash


class BufferPolicy(WaterfallPolicy):
    """The waterfall, plus restoration of free cash to its opening level by selling;
    borrowing covers only what sales cannot."""

    name: ClassVar[PolicyName] = PolicyName.BUFFER

    def raise_cash(self, draft: DecisionDraft, forecast: Forecast) -> None:
        """Sell to the buffer target, then borrow the rest."""
        need = max(buffer_target(forecast, self.config) - forecast.projected_cash, 0.0)
        rest = self.sell_in_order(draft, need, forecast.lender_dues)
        if rest > AMOUNT_FLOOR:
            self.borrow(draft, rest)


class BorrowedBufferPolicy(WaterfallPolicy):
    """The buffer policy with the restoration borrowed first and sales only for what
    borrowing cannot cover."""

    name: ClassVar[PolicyName] = PolicyName.BORROWED_BUFFER

    def raise_cash(self, draft: DecisionDraft, forecast: Forecast) -> None:
        """Borrow the restoration, then sell the rest of the shortfall."""
        need = max(buffer_target(forecast, self.config) - forecast.projected_cash, 0.0)
        restoration = max(need - forecast.shortfall, 0.0)
        extra = self.borrow(draft, restoration) if restoration > AMOUNT_FLOOR else 0.0
        rolled_short = (1.0 - self.availability_forecast(draft.view)) * extra
        need = need - extra + rolled_short
        self.sell_in_order(draft, need, forecast.lender_dues + rolled_short)


RULE_POLICIES: Final[Mapping[PolicyName, type[WaterfallPolicy]]] = {
    PolicyName.NO_SALES: NoSalesPolicy,
    PolicyName.WATERFALL: WaterfallPolicy,
    PolicyName.BUFFER: BufferPolicy,
    PolicyName.BORROWED_BUFFER: BorrowedBufferPolicy,
}
"""Rule policy of each name."""


def rule_policy(
    name: PolicyName | str,
    config: FundConfig,
    validator: ActionValidator | None = None,
    *,
    uncommitted_forecast: UncommittedForecast | str = UncommittedForecast.AS_TODAY,
) -> WaterfallPolicy:
    """The rule policy of a name, forecasting tomorrow's rollover of uncommitted funding as
    ``uncommitted_forecast`` states.

    Raises:
        ActionError: If no rule policy has that name or the forecast is unknown.
    """
    try:
        key = PolicyName(name)
        forecast = UncommittedForecast(uncommitted_forecast)
    except ValueError:
        raise ActionError(
            f"no rule policy named {name!r} with forecast {uncommitted_forecast!r}"
        ) from None
    return RULE_POLICIES[key](config, validator, uncommitted_forecast=forecast)
