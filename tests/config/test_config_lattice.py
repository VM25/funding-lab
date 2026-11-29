import json
from pathlib import Path
from typing import Any

import pytest
from config_testing import CONFIG_DIR, LATTICE_PATH, REGIMES_PATH, reference_config
from pydantic import ValidationError
from typer.testing import CliRunner

from marginbound.config.cli import app
from marginbound.config.lattice import (
    FundingLattice,
    all_passed,
    funding_consistency,
    lattice_json,
    load_funding_lattice,
)
from marginbound.config.schema import ConfigError, CostLevel, RegimeSet, load_regime_set

runner = CliRunner()


@pytest.fixture
def lattice() -> FundingLattice:
    return load_funding_lattice(LATTICE_PATH)


@pytest.fixture
def regimes() -> RegimeSet:
    return load_regime_set(REGIMES_PATH)


def test_lattice_preset_round_trip(lattice: FundingLattice) -> None:
    assert FundingLattice.model_validate_json(lattice.model_dump_json()) == lattice
    assert LATTICE_PATH.read_text(encoding="utf-8") == lattice_json(lattice)


def test_lattice_levels_and_profile(lattice: FundingLattice) -> None:
    levels = lattice.levels
    assert levels.overnight_rollover == (1.0, 0.5, 0.25, 0.0)
    assert levels.repo_haircut == (0.05, 0.07, 0.10)
    assert levels.uncommitted_availability == (1.0, 0.0)
    assert levels.term_renewal == (True, False)
    assert levels.ia_multiplier == (1.0, 1.5)
    assert levels.standby_limit == (0.0, 5.0)
    assert levels.point_count == 192
    assert len(lattice.points()) == 192
    assert len(set(lattice.points())) == 192
    assert lattice.points()[0] == (1.0, 0.05, 1.0, True, 1.0, 0.0)
    assert lattice.onset_day == 5
    profile = lattice.time_profile
    assert profile.overnight_rollover_applies == "onset_day_only"
    assert profile.overnight_rollover_after == 1.0
    assert profile.uncommitted_availability_lag_days == 0
    assert profile.repo_haircut_lag_days == 1
    assert profile.term_renewal_scope == "renewal_notice_on_or_after_onset"
    assert profile.liquidation_lag_days == 0
    assert profile.liquidation_level_day == "execution_day"
    assert profile.ia_multiplier_notice_offset_days == 0
    assert profile.ia_multiplier_effective_lag_days == 1
    assert profile.standby_limit_from == "as_of"


def test_liquidation_follows_the_haircut(lattice: FundingLattice) -> None:
    assert [lattice.liquidation_cost(h) for h in (0.05, 0.07, 0.10)] == [
        CostLevel.NORMAL,
        CostLevel.STRESSED,
        CostLevel.SEVERE,
    ]
    with pytest.raises(KeyError):
        lattice.liquidation_cost(0.06)


@pytest.mark.parametrize(
    ("name", "coordinates"),
    [
        ("normal", (1.0, 0.05, 1.0, True, 1.0)),
        ("tightened", (0.5, 0.07, 0.0, True, 1.0)),
        ("severe", (0.25, 0.10, 0.0, False, 1.5)),
        ("complete_withdrawal", (0.0, 0.05, 0.0, True, 1.0)),
    ],
)
def test_named_points(
    lattice: FundingLattice, name: str, coordinates: tuple[float, float, float, bool, float]
) -> None:
    point = lattice.named_point(name)
    assert (
        point.overnight_rollover,
        point.repo_haircut,
        point.uncommitted_availability,
        point.term_renewal,
        point.ia_multiplier,
    ) == coordinates


def test_regimes_and_reference_agree_with_the_lattice(
    lattice: FundingLattice, regimes: RegimeSet
) -> None:
    checks = funding_consistency(lattice, regimes, reference_config())
    assert all_passed(checks), [check for check in checks if not check.passed]
    assert len(checks) == 1 + 12 * 3 + 1 + 2 + 1


def _data(lattice: FundingLattice) -> dict[str, Any]:
    return lattice.model_dump(mode="json")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("levels", "repo_haircut"), [0.05, 0.05, 0.10]),
        (("levels", "overnight_rollover"), [1.0, 1.5]),
        (("levels", "term_renewal"), []),
        (("liquidation_by_haircut", 2, "repo_haircut"), 0.07),
        (("liquidation_by_haircut",), [{"repo_haircut": 0.05, "liquidation_cost": "normal"}]),
        (("named_points", 0, "repo_haircut"), 0.06),
        (("named_points", 1, "name"), "normal"),
        (("time_profile", "repo_haircut_lag_days"), 0),
        (("time_profile", "liquidation_lag_days"), 1),
        (("time_profile", "liquidation_level_day"), "settlement_day"),
        (("time_profile", "term_renewal_scope"), "maturity_on_or_after_onset"),
        (("schema_version",), 2),
    ],
)
def test_lattice_rejects_inconsistent_input(
    lattice: FundingLattice, path: tuple[str | int, ...], value: Any
) -> None:
    data = _data(lattice)
    node: Any = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValidationError):
        FundingLattice.model_validate(data)


def test_regime_mismatch_is_reported(lattice: FundingLattice, regimes: RegimeSet) -> None:
    data = regimes.model_dump(mode="json")
    data["regimes"][1]["repo_haircut"] = 0.10
    data["onset_day"] = 6
    checks = funding_consistency(lattice, RegimeSet.model_validate(data), reference_config())
    failed = {check.name for check in checks if not check.passed}
    assert failed == {"onset_day", "regime.tightened.repo_haircut"}
    data["regimes"][1]["liquidation_cost"] = "severe"
    checks = funding_consistency(lattice, RegimeSet.model_validate(data), reference_config())
    assert "regime.tightened.liquidation_cost" in {c.name for c in checks if not c.passed}


def test_unknown_regime_is_reported(lattice: FundingLattice, regimes: RegimeSet) -> None:
    data = regimes.model_dump(mode="json")
    data["regimes"][2]["name"] = "extreme"
    checks = funding_consistency(lattice, RegimeSet.model_validate(data), reference_config())
    assert [check.name for check in checks if not check.passed] == ["regime.extreme.named_point"]


def test_normal_haircut_must_equal_the_configuration(
    lattice: FundingLattice, regimes: RegimeSet
) -> None:
    data = reference_config().model_dump(mode="json")
    data["repo"]["haircut"] = 0.04
    config = type(reference_config()).model_validate(data)
    checks = funding_consistency(lattice, regimes, config)
    assert [check.name for check in checks if not check.passed] == [
        "normal.repo_haircut_equals_configuration"
    ]


def test_regimes_change_liquidation_on_the_onset_day(regimes: RegimeSet) -> None:
    for regime in regimes.regimes:
        assert regime.liquidation_lag_days == 0
        assert regime.liquidation_level_day == "execution_day"
        assert regime.term_renewal_scope == "renewal_notice_on_or_after_onset"
    data = regimes.model_dump(mode="json")
    data["regimes"][1]["liquidation_lag_days"] = 1
    with pytest.raises(ValidationError):
        RegimeSet.model_validate(data)


def test_multiplier_lag_must_equal_each_notice_period(
    lattice: FundingLattice, regimes: RegimeSet
) -> None:
    data = reference_config().model_dump(mode="json")
    data["agreements"][1]["independent_amount"]["multiplier_notice_days"] = 2
    config = type(reference_config()).model_validate(data)
    checks = funding_consistency(lattice, regimes, config)
    failed = [check for check in checks if not check.passed]
    assert [check.name for check in failed] == [
        "agreement.dealer_b.ia_multiplier_effective_lag_days"
    ]
    assert (failed[0].expected, failed[0].actual) == ("1", "2")


@pytest.mark.parametrize(
    ("limit", "sensitivities"),
    [(5.0, []), (4.0, [0.0]), (5.0, [0.0, 2.5]), (0.0, [5.0])],
)
def test_standby_limit_levels_must_equal_the_configuration(
    lattice: FundingLattice, regimes: RegimeSet, limit: float, sensitivities: list[float]
) -> None:
    data = reference_config().model_dump(mode="json")
    data["standby"]["limit"] = limit
    data["standby"]["limit_sensitivities"] = sensitivities
    config = type(reference_config()).model_validate(data)
    passed = {check.name: check.passed for check in funding_consistency(lattice, regimes, config)}
    assert passed["standby_limit_levels_equal_configuration"] is (
        sorted({limit, *sensitivities}) == [0.0, 5.0]
    )
    assert [name for name, ok in passed.items() if not ok] in (
        [],
        ["standby_limit_levels_equal_configuration"],
    )


def test_load_errors_are_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_funding_lattice(tmp_path / "missing.json")
    with pytest.raises(ConfigError):
        load_funding_lattice(REGIMES_PATH)


def test_cli_lattice_passes_on_the_presets() -> None:
    result = runner.invoke(
        app,
        [
            "lattice",
            "--lattice",
            str(LATTICE_PATH),
            "--regimes",
            str(REGIMES_PATH),
            "--reference",
            str(CONFIG_DIR / "reference.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "192 points, 4 named points, onset day 5" in result.output
    assert "normal.repo_haircut_equals_configuration" in result.output
    assert result.output.strip().endswith("consistent")


def test_cli_lattice_exit_codes(tmp_path: Path, regimes: RegimeSet) -> None:
    data = regimes.model_dump(mode="json")
    data["regimes"][0]["ia_multiplier"] = 1.5
    mismatched = tmp_path / "regimes.json"
    mismatched.write_text(json.dumps(data), encoding="utf-8")
    base = ["lattice", "--lattice", str(LATTICE_PATH)]
    reference = ["--reference", str(CONFIG_DIR / "reference.json")]
    result = runner.invoke(app, [*base, "--regimes", str(mismatched), *reference, "--json"])
    assert result.exit_code == 1
    failed = [row["name"] for row in json.loads(result.output) if not row["passed"]]
    assert failed == ["regime.normal.ia_multiplier"]
    missing = str(tmp_path / "missing.json")
    assert runner.invoke(app, [*base, "--regimes", missing, *reference]).exit_code == 2
