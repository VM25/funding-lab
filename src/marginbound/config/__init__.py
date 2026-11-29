"""Fund configuration: schema, simulation calendar, opening feasibility and grid."""

from marginbound.config.grid import GridError, GridPoint, build_grid, grid_rows, write_grid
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
    "GridError",
    "GridPoint",
    "OpeningReport",
    "RegimeSet",
    "Status",
    "TimeGrid",
    "build_grid",
    "build_time_grid",
    "grid_rows",
    "independent_amount_requirements",
    "load_fund_config",
    "load_regime_set",
    "opening_report",
    "write_grid",
]
