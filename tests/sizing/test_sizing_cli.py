"""Sizing command-line interface on the synthetic parameter fixture."""

import json

from sizing_testing import FIXTURE
from typer.testing import CliRunner

from marginbound.sizing.cli import app
from marginbound.sizing.family import FAMILY

runner = CliRunner()


def test_sizing_cli_thresholds_json() -> None:
    result = runner.invoke(app, ["thresholds", "--parameters", str(FIXTURE), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["simplifications"]
    rows = payload["rows"]
    assert len(rows) == 2 * 4 * 2
    normal = next(
        row
        for row in rows
        if row["funding"] == "normal"
        and row["standby_limit"] == 5.0
        and row["timing"] == "before_onset"
    )
    assert normal["resources"] == {"free_cash": 10.0, "uncommitted": 20.0, "standby": 5.0}


def test_sizing_cli_run_small() -> None:
    result = runner.invoke(
        app,
        ["run", "--parameters", str(FIXTURE), "--paths", "50", "--chunk", "20", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["summary"]["incidence"]["paths"] == 50
    assert payload["summary"]["simplifications"]
    assert payload["summary"]["tail"]["equity_compared"] is False
    assert payload["funding"] == "normal"
    assert payload["point"] == "rho1-h5-k1-renew-m1-s5"
    assert payload["distribution"] == "student_t" and payload["nu"] == 4.0
    assert payload["flat_path"]["flat_path_failure"] is False
    assert payload["flat_path"]["deterministic_boundary"] is False


def test_sizing_cli_run_gaussian_sensitivity() -> None:
    """The Gaussian is selected explicitly; the severe regime with no sales is a flat-path
    failure on day 10 (term 1)."""
    result = runner.invoke(
        app,
        [
            "run",
            "--parameters",
            str(FIXTURE),
            "--paths",
            "30",
            "--distribution",
            "gaussian",
            "--funding",
            "severe",
            "--policy",
            "no_sales",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["distribution"] == "gaussian" and payload["nu"] is None
    label = payload["flat_path"]
    assert label["flat_path_failure"] is True
    assert (label["flat"]["day"], label["flat"]["detail"]) == (10, "term_1")
    assert label["deterministic_boundary"] == (payload["summary"]["incidence"]["failures"] == 30)


def test_sizing_cli_run_lattice_point_and_policy() -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--parameters",
            str(FIXTURE),
            "--paths",
            "20",
            "--point",
            "rho0.5-h10-k0-norenew-m1.5-s0",
            "--policy",
            "borrowed_buffer",
            "--covariance",
            "rate_stressed",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["policy"] == "borrowed_buffer"
    assert payload["options"]["standby_limit"] == 0.0
    assert payload["nu"] == 4.0


def test_sizing_cli_family() -> None:
    result = runner.invoke(app, ["family", "--json"])
    assert result.exit_code == 0, result.output
    labels = [member["label"] for member in json.loads(result.output)["family"]]
    assert labels == list(FAMILY)


def test_sizing_cli_invalid_input_exits_2() -> None:
    result = runner.invoke(app, ["run", "--parameters", "missing.json", "--paths", "5"])
    assert result.exit_code == 2
    result = runner.invoke(
        app, ["run", "--parameters", str(FIXTURE), "--funding", "unknown", "--paths", "5"]
    )
    assert result.exit_code == 2
    result = runner.invoke(
        app, ["run", "--parameters", str(FIXTURE), "--point", "rho2-h5", "--paths", "5"]
    )
    assert result.exit_code == 2
    result = runner.invoke(
        app,
        ["run", "--parameters", str(FIXTURE), "--funding", "complete_withdrawal", "--paths", "5"],
    )
    assert result.exit_code == 2
    result = runner.invoke(
        app, ["run", "--parameters", str(FIXTURE), "--regimes", "missing.json", "--paths", "5"]
    )
    assert result.exit_code == 2
