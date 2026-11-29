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
        ["sizing", "select"],
    ],
)
def test_sub_command_help_exits_zero(command: list[str]) -> None:
    result = runner.invoke(app, [*command, "--help"])
    assert result.exit_code == 0, result.output
