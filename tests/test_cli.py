import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from marginbound import __version__
from marginbound.cli import app

runner = CliRunner()


def test_version_prints_package_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == __version__


@pytest.mark.parametrize(
    "command",
    [
        ["data"],
        ["calibrate"],
        ["config"],
        ["config", "grid"],
        ["sizing"],
        ["sizing", "run"],
        ["sizing", "thresholds"],
        ["sizing", "flat"],
        ["sizing", "family"],
    ],
)
def test_sub_command_help_exits_zero(command: list[str]) -> None:
    result = runner.invoke(app, [*command, "--help"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "command",
    [
        ["run"],
        ["run", "study"],
        ["run", "scenario"],
        ["run", "budget"],
        ["run", "results"],
        ["run", "dependence"],
        ["stress"],
        ["stress", "run"],
        ["stress", "reverse"],
        ["verify"],
        ["verify", "invariants"],
        ["verify", "reproduction"],
    ],
)
def test_study_command_help_exits_zero(command: list[str]) -> None:
    result = runner.invoke(app, [*command, "--help"])
    assert result.exit_code == 0, result.output


def test_budget_prints_every_group_without_running() -> None:
    result = runner.invoke(app, ["run", "budget", "--json"])
    assert result.exit_code == 0, result.output
    record = json.loads(result.output)
    groups = [row["group"] for row in record["groups"]]
    assert groups == ["A", "C", "B", "D", "E", "F", "G", "H", "I", "J"]
    totals = record["totals"]
    assert totals["searches"] == 638
    assert totals["path_runs"] == sum(row["path_runs"] for row in record["groups"])
    table = runner.invoke(app, ["run", "budget", "--rule-seconds", "0.05", "--occupancy", "6"])
    assert table.exit_code == 0 and "projected wall time" in table.output


def test_a_reduced_plan_needs_a_separate_study_root(tmp_path: Path) -> None:
    protocol = tmp_path / "design.md"
    protocol.write_text("design")
    result = runner.invoke(app, ["run", "study", "--protocol", str(protocol), "--scale", "0.01"])
    assert result.exit_code == 1
    assert "separate --study-root" in result.output
