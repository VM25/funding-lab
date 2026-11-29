"""Every committed preset validates against the current schema and cross-checks."""

from pathlib import Path

import pytest
from config_testing import CONFIG_DIR, CONTROL_PATH, GRID_DIR, LATTICE_PATH, REGIMES_PATH

from marginbound.config.lattice import FundingLattice, funding_consistency, load_funding_lattice
from marginbound.config.schema import FundConfig, RegimeSet, load_fund_config, load_regime_set

REFERENCE_PATH = CONFIG_DIR / "reference.json"
GRID_PATHS = tuple(sorted(GRID_DIR.glob("*.json")))
ALL_FUND_PATHS = (REFERENCE_PATH, CONTROL_PATH, *GRID_PATHS)


def test_preset_set_is_complete() -> None:
    assert REFERENCE_PATH.is_file()
    assert CONTROL_PATH.is_file()
    assert len(GRID_PATHS) == 11
    assert REGIMES_PATH.is_file()
    assert LATTICE_PATH.is_file()


@pytest.mark.parametrize("path", ALL_FUND_PATHS, ids=lambda path: path.stem)
def test_fund_preset_validates(path: Path) -> None:
    config = load_fund_config(path)
    assert isinstance(config, FundConfig)
    assert FundConfig.model_validate(config.model_dump(mode="json")) == config


def test_regime_preset_validates() -> None:
    regimes = load_regime_set(REGIMES_PATH)
    assert isinstance(regimes, RegimeSet)
    assert RegimeSet.model_validate(regimes.model_dump(mode="json")) == regimes


def test_lattice_preset_validates() -> None:
    lattice = load_funding_lattice(LATTICE_PATH)
    assert isinstance(lattice, FundingLattice)
    assert FundingLattice.model_validate(lattice.model_dump(mode="json")) == lattice


@pytest.mark.parametrize("path", ALL_FUND_PATHS, ids=lambda path: path.stem)
def test_fund_preset_is_consistent_with_lattice_and_regimes(path: Path) -> None:
    checks = funding_consistency(
        load_funding_lattice(LATTICE_PATH), load_regime_set(REGIMES_PATH), load_fund_config(path)
    )
    failed = [check for check in checks if not check.passed]
    assert not failed, failed
