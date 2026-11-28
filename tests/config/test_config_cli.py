import json
from pathlib import Path

from config_testing import CONFIG_DIR
from typer.testing import CliRunner

from marginbound.config.cli import app

runner = CliRunner()


def test_validate_reference_is_feasible() -> None:
    result = runner.invoke(app, ["validate", str(CONFIG_DIR / "reference.json")])
    assert result.exit_code == 0
    assert "repo.coverage" in result.output
    assert result.output.strip().endswith("feasible")


def test_validate_json_output() -> None:
    result = runner.invoke(app, ["validate", str(CONFIG_DIR / "reference.json"), "--json"])
    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["feasible"] is True
    assert report["balance_sheet"]["nav"] == 100.0


def test_validate_infeasible_exit_code() -> None:
    result = runner.invoke(app, ["validate", str(CONFIG_DIR / "l2.json")])
    assert result.exit_code == 1
    assert result.output.strip().endswith("infeasible")


def test_validate_invalid_input_exit_code(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text('{"schema_version": 1}', encoding="utf-8")
    assert runner.invoke(app, ["validate", str(broken)]).exit_code == 2
    assert runner.invoke(app, ["validate", str(tmp_path / "missing.json")]).exit_code == 2
