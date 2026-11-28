"""Fund configuration: schema, simulation calendar and opening feasibility."""

from marginbound.config.opening import OpeningReport, Status, opening_report
from marginbound.config.schedule import independent_amount_requirements
from marginbound.config.schema import (
    ConfigError,
    FundConfig,
    RegimeSet,
    load_fund_config,
    load_regime_set,
)
from marginbound.config.timegrid import CalendarError, TimeGrid, build_time_grid

__all__ = [
    "CalendarError",
    "ConfigError",
    "FundConfig",
    "OpeningReport",
    "RegimeSet",
    "Status",
    "TimeGrid",
    "build_time_grid",
    "independent_amount_requirements",
    "load_fund_config",
    "load_regime_set",
    "opening_report",
]
