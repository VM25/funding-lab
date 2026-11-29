"""Sizing command-line interface on the synthetic parameter fixture."""

import json

from sizing_testing import FIXTURE
from typer.testing import CliRunner

from marginbound.sizing.cli import app
from marginbound.sizing.model import BUFFER_POLICY_NOTE, BUFFER_RESTORE_NOTES, BufferRestore

runner = CliRunner()


def test_sizing_cli_thresholds_json() -> None:
    result = runner.invoke(app, ["thresholds", "--parameters", str(FIXTURE), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["simplifications"]
    assert payload["rows"][0]["resources"] == {
        "free_cash": 10.0,
        "uncommitted": 20.0,
        "standby": 5.0,
    }


def test_sizing_cli_run_small() -> None:
    result = runner.invoke(
        app,
        ["run", "--parameters", str(FIXTURE), "--paths", "50", "--chunk", "20", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["summary"]["incidence"]["paths"] == 50
    assert payload["summary"]["simplifications"]
    assert "policy_note" not in payload


def test_sizing_cli_run_buffer_states_policy_note() -> None:
    result = runner.invoke(
        app,
        ["run", "--parameters", str(FIXTURE), "--paths", "20", "--policy", "buffer", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["policy_note"] == BUFFER_POLICY_NOTE


def test_sizing_cli_run_buffer_restore_option() -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--parameters",
            str(FIXTURE),
            "--paths",
            "20",
            "--policy",
            "buffer",
            "--buffer-restore",
            "sell_first",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["policy_note"] == BUFFER_RESTORE_NOTES[BufferRestore.SELL_FIRST]
    assert payload["options"]["buffer_restore"] == "sell_first"


def test_sizing_cli_invalid_input_exits_2() -> None:
    result = runner.invoke(app, ["run", "--parameters", "missing.json", "--paths", "5"])
    assert result.exit_code == 2
    result = runner.invoke(
        app, ["run", "--parameters", str(FIXTURE), "--funding", "unknown", "--paths", "5"]
    )
    assert result.exit_code == 2
