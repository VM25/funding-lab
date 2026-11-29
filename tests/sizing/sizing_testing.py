"""Helpers shared by the sizing tests."""

from functools import cache
from pathlib import Path

import numpy as np

from marginbound.calibration.parameters import ParameterFile, read_parameters
from marginbound.config.lattice import FundingLattice, load_funding_lattice
from marginbound.config.schema import (
    CostLevel,
    FundConfig,
    RegimeSet,
    load_fund_config,
    load_regime_set,
)
from marginbound.sizing.funding import FundingScenario, NormalTerms, named_point
from marginbound.sizing.paths import DEFAULT_NODES, MarketPaths, deterministic_paths

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
FIXTURE = ROOT / "tests" / "fixtures" / "parameters_synthetic.json"
HORIZON = 30


@cache
def reference_config() -> FundConfig:
    """The reference configuration preset."""
    return load_fund_config(CONFIG_DIR / "reference.json")


@cache
def control_config() -> FundConfig:
    """The right-way control configuration preset."""
    return load_fund_config(CONFIG_DIR / "control.json")


@cache
def synthetic_parameters() -> ParameterFile:
    """The synthetic parameter fixture."""
    return read_parameters(FIXTURE)


@cache
def funding_lattice() -> FundingLattice:
    """The funding-lattice preset."""
    return load_funding_lattice(CONFIG_DIR / "lattice.json")


@cache
def funding_regimes() -> RegimeSet:
    """The funding-regime preset."""
    return load_regime_set(CONFIG_DIR / "regimes.json")


NORMAL_TERMS = NormalTerms(
    overnight_rollover=1.0,
    uncommitted_availability=1.0,
    repo_haircut=0.05,
    term_renewal=True,
    ia_multiplier=1.0,
    liquidation_cost=CostLevel.NORMAL,
)
"""Normal terms of the reference: full rollover and availability, 5% haircut, renewal,
multiplier 1, normal sale cost."""


def named_scenario(name: str, standby_limit: float = 5.0) -> FundingScenario:
    """Scenario of a named lattice point (onset day 5)."""
    lattice = funding_lattice()
    return named_point(lattice, name, standby_limit).scenario(lattice)


def scenario(
    *,
    onset_day: int = 1,
    rollover_onset: float = 1.0,
    availability: float = 1.0,
    renewal: bool = True,
    haircut: float = 0.05,
    cost: CostLevel = CostLevel.NORMAL,
    multiplier: float = 1.0,
) -> FundingScenario:
    """Scenario with normal terms except those given; full rollover after onset."""
    return FundingScenario(
        name="test",
        onset_day=onset_day,
        overnight_rollover_onset=rollover_onset,
        overnight_rollover_after=1.0,
        uncommitted_availability=availability,
        availability_lag_days=0,
        term_renewal=renewal,
        repo_haircut=haircut,
        haircut_lag_days=1,
        liquidation_cost=cost,
        liquidation_lag_days=0,
        ia_multiplier=multiplier,
        ia_notice_offset_days=0,
        ia_effective_lag_days=1,
        normal=NORMAL_TERMS,
    )


def equity_path(levels: dict[int, float], n_days: int = HORIZON) -> MarketPaths:
    """One path: ``S / S0`` set to ``levels[d]`` from the close of day ``d`` on; flat rates."""
    ratio = np.ones((1, n_days + 1))
    for day, level in sorted(levels.items()):
        ratio[0, day:] = level
    return deterministic_paths(ratio, np.zeros((1, n_days + 1, len(DEFAULT_NODES))))


def rate_path(day: int, change: float, n_days: int = HORIZON) -> MarketPaths:
    """One path: every node moves by ``change`` (decimal) at the close of ``day``."""
    nodes = np.zeros((1, n_days + 1, len(DEFAULT_NODES)))
    nodes[0, day:, :] = change
    return deterministic_paths(np.ones((1, n_days + 1)), nodes)
