"""Fund configuration: schema, calendar, opening feasibility, grid, control and lattice."""

from marginbound.config.control import right_way_control
from marginbound.config.grid import GridError, GridPoint, build_grid, grid_rows, write_grid
from marginbound.config.lattice import (
    FundingLattice,
    funding_consistency,
    load_funding_lattice,
)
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
    "FundingLattice",
    "GridError",
    "GridPoint",
    "OpeningReport",
    "RegimeSet",
    "Status",
    "TimeGrid",
    "build_grid",
    "build_time_grid",
    "funding_consistency",
    "grid_rows",
    "independent_amount_requirements",
    "load_fund_config",
    "load_funding_lattice",
    "load_regime_set",
    "opening_report",
    "right_way_control",
    "write_grid",
]
