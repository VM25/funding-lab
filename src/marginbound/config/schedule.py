"""Independent-amount requirement per netting set from the trade table and schedule."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from marginbound.config.schema import (
    EquityForward,
    FundConfig,
    IndependentAmountTerms,
    OvernightIndexSwap,
    Trade,
)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RequirementComponent(_Model):
    """Contribution of one trade: notional x schedule rate (USD millions)."""

    trade_id: str
    instrument: str
    notional: float
    rate: float
    amount: float


class NettingSetRequirement(_Model):
    """Independent amount required by one dealer (USD millions)."""

    dealer_id: str
    components: tuple[RequirementComponent, ...]
    multiplier: float
    schedule_total: float
    """Sum of components before the multiplier."""
    requirement: float
    """Schedule total times the multiplier."""


def trade_rate(trade: Trade, terms: IndependentAmountTerms) -> float:
    """Schedule rate applied to the trade notional."""
    match trade:
        case EquityForward():
            return terms.equity_forward_rate
        case OvernightIndexSwap():
            return terms.swap_rates.rate(trade.duration_bucket)


def independent_amount_requirements(
    config: FundConfig, multiplier: float | None = None
) -> tuple[NettingSetRequirement, ...]:
    """Requirement for every netting set, in agreement order.

    The multiplier defaults to the one in each agreement; an explicit value overrides it
    for every netting set.
    """
    results: list[NettingSetRequirement] = []
    for agreement in config.agreements:
        terms = agreement.independent_amount
        applied = terms.multiplier if multiplier is None else multiplier
        if applied < 1.0:
            raise ValueError("the independent-amount multiplier must be at least 1")
        components = tuple(
            RequirementComponent(
                trade_id=trade.trade_id,
                instrument=trade.instrument,
                notional=trade.notional,
                rate=trade_rate(trade, terms),
                amount=trade.notional * trade_rate(trade, terms),
            )
            for trade in config.trades
            if trade.netting_set == agreement.dealer_id
        )
        total = sum(component.amount for component in components)
        results.append(
            NettingSetRequirement(
                dealer_id=agreement.dealer_id,
                components=components,
                multiplier=applied,
                schedule_total=total,
                requirement=total * applied,
            )
        )
    return tuple(results)
