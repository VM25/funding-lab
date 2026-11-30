"""The configuration family: six configurations fixed by design, the five optional grid
points and the one point that cannot be built (6.4x with cash 20: only 2.63 of
unencumbered T2 remains to fund a 10 increase in cash)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import pytest
from stress_testing import ROOT, lattice, reference_config, reference_parameters, regimes

from marginbound.config.opening import opening_report
from marginbound.stress.cells import CONFIGURATION_FAMILY, CONSTRUCTIBLE_CONFIGURATIONS
from marginbound.stress.family import (
    FAMILY,
    GRID_POINTS,
    OPTIONAL,
    FamilyError,
    family_configurations,
    family_report,
    leverage_and_cash,
    load_configuration,
)
from marginbound.stress.variants import changed_fields


def test_the_family_is_fixed_by_design() -> None:
    assert FAMILY == CONFIGURATION_FAMILY
    assert [leverage_and_cash(c) for c in FAMILY] == [
        (1.4, 10.0),
        (2.4, 10.0),
        (4.4, 10.0),
        (6.4, 10.0),
        (1.4, 5.0),
        (1.4, 20.0),
    ]
    assert len(OPTIONAL) == 5 and not set(OPTIONAL) & set(FAMILY)
    assert len(GRID_POINTS) == 12
    assert set(CONSTRUCTIBLE_CONFIGURATIONS) == set(GRID_POINTS) - {"lev64-cash20"}


def test_the_reference_grid_point_is_the_reference_fund() -> None:
    assert changed_fields(reference_config(), load_configuration(ROOT, "lev14-cash10")) == ("name",)


def test_family_report() -> None:
    report = family_report(ROOT, reference_parameters(), lattice(), regimes())
    by_id = {member.identifier: member for member in report}
    assert set(by_id) == set(GRID_POINTS)
    for identifier in CONSTRUCTIBLE_CONFIGURATIONS:
        member = by_id[identifier]
        assert member.constructible and member.feasible and member.lattice_consistent, member
        assert member.in_family is (identifier in FAMILY)
    missing = by_id["lev64-cash20"]
    assert not missing.constructible and not missing.feasible
    assert "T2" in missing.reason and "2.63" in missing.reason


def test_family_configurations_open_with_their_balance_sheets() -> None:
    configurations = family_configurations(ROOT, include_optional=True)
    assert tuple(configurations) == (*FAMILY, *OPTIONAL)
    for identifier, config in configurations.items():
        leverage, cash = leverage_and_cash(identifier)
        sheet = opening_report(config).balance_sheet
        assert sheet.nav == pytest.approx(100.0, abs=1e-9)
        assert sheet.total_assets / sheet.nav == pytest.approx(leverage, abs=1e-9)
        assert config.opening_cash == pytest.approx(cash, abs=1e-9)


def test_unknown_configurations_are_refused() -> None:
    for identifier in ("lev64-cash20", "lev14-cash15", "reference"):
        with pytest.raises(FamilyError):
            load_configuration(ROOT, identifier)
    with pytest.raises(FamilyError):
        leverage_and_cash("lev15-cash10")
