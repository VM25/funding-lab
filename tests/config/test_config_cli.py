import json
from pathlib import Path

from config_testing import CONFIG_DIR, reference_config
from typer.testing import CliRunner

from marginbound.config.cli import app
from marginbound.config.schema import fund_config_json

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


def test_validate_infeasible_exit_code(tmp_path: Path) -> None:
    data = reference_config().model_dump(mode="json")
    data["repo"]["tranches"][1]["principal"] = 25.0
    path = tmp_path / "over_borrowed.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 1
    assert "repo.coverage" in result.output
    assert result.output.strip().endswith("infeasible")


def test_grid_report_lists_every_point() -> None:
    result = runner.invoke(
        app, ["grid", "report", "--reference", str(CONFIG_DIR / "reference.json")]
    )
    assert result.exit_code == 1
    assert result.output.count("  constructible\n") == 11
    assert "lev64-cash20  leverage 6.4x  cash 20.00  not constructible" in result.output
    assert "hedge ratio              0.853104" in result.output


def test_grid_report_json() -> None:
    result = runner.invoke(
        app, ["grid", "report", "--reference", str(CONFIG_DIR / "reference.json"), "--json"]
    )
    rows = json.loads(result.output)
    assert [row["label"] for row in rows][:3] == ["lev14-cash5", "lev14-cash10", "lev14-cash20"]
    assert len(rows) == 12
    assert sum(not row["constructible"] for row in rows) == 1


def test_grid_build_writes_constructible_points(tmp_path: Path) -> None:
    reference = tmp_path / "reference.json"
    reference.write_text(fund_config_json(reference_config()), encoding="utf-8")
    out = tmp_path / "grid"
    result = runner.invoke(app, ["grid", "build", "--reference", str(reference), "--out", str(out)])
    assert result.exit_code == 1
    assert len(list(out.glob("*.json"))) == 11
    assert not (out / "lev64-cash20.json").exists()
    assert "lev64-cash20  not constructible" in result.output


def test_validate_invalid_input_exit_code(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text('{"schema_version": 1}', encoding="utf-8")
    assert runner.invoke(app, ["validate", str(broken)]).exit_code == 2
    assert runner.invoke(app, ["validate", str(tmp_path / "missing.json")]).exit_code == 2
    missing = str(tmp_path / "missing.json")
    assert runner.invoke(app, ["grid", "report", "--reference", missing]).exit_code == 2
