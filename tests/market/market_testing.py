"""Helpers shared by the market tests."""

from functools import cache
from pathlib import Path

from marginbound.calibration.parameters import ParameterFile, read_parameters
from marginbound.config.schema import TimeSettings, load_fund_config

ROOT = Path(__file__).resolve().parents[2]
PARAMETERS_PATH = ROOT / "data" / "calibration" / "parameters.json"
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "parameters_synthetic.json"


@cache
def reference_time() -> TimeSettings:
    """Time settings of the reference configuration."""
    return load_fund_config(ROOT / "config" / "reference.json").time


@cache
def calibrated_parameters() -> ParameterFile:
    """The calibrated parameter file."""
    return read_parameters(PARAMETERS_PATH)


@cache
def synthetic_parameters() -> ParameterFile:
    """The synthetic parameter fixture."""
    return read_parameters(FIXTURE_PATH)
