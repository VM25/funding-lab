from pathlib import Path

from config_testing import CONFIG_DIR, CONTROL_PATH, reference_config
from typer.testing import CliRunner

from marginbound.config.cli import app
from marginbound.config.control import right_way_control
from marginbound.config.opening import opening_report
from marginbound.config.schema import (
    EquityForward,
    ForwardPosition,
    OvernightIndexSwap,
    SwapPosition,
    fund_config_json,
    load_fund_config,
)

runner = CliRunner()


def test_control_preset_matches_the_rule() -> None:
    expected = right_way_control(reference_config())
    assert load_fund_config(CONTROL_PATH) == expected
    assert CONTROL_PATH.read_text(encoding="utf-8") == fund_config_json(expected)


def test_control_reverses_every_trade_and_nothing_else() -> None:
    reference = reference_config()
    control = load_fund_config(CONTROL_PATH)
    assert control.name == "control"
    for trade in control.trades:
        match trade:
            case EquityForward():
                assert trade.position is ForwardPosition.LONG
            case OvernightIndexSwap():
                assert trade.position is SwapPosition.RECEIVE_FIXED
    restored = [
        trade.model_copy(
            update={
                "position": ForwardPosition.SHORT
                if isinstance(trade, EquityForward)
                else SwapPosition.PAY_FIXED
            }
        )
        for trade in control.trades
    ]
    assert tuple(restored) == reference.trades
    assert control.model_copy(update={"name": reference.name, "trades": reference.trades}) == (
        reference
    )


def test_control_is_feasible() -> None:
    report = opening_report(load_fund_config(CONTROL_PATH))
    assert report.feasible
    assert report.balance_sheet.nav == 100.0
    reference = opening_report(reference_config())
    assert [check.surplus for check in report.checks] == [
        check.surplus for check in reference.checks
    ]


def test_cli_control_writes_the_preset(tmp_path: Path) -> None:
    out = tmp_path / "control.json"
    result = runner.invoke(
        app, ["control", "--reference", str(CONFIG_DIR / "reference.json"), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "feasible" in result.output
    assert out.read_text(encoding="utf-8") == CONTROL_PATH.read_text(encoding="utf-8")
    result = runner.invoke(app, ["validate", str(CONTROL_PATH)])
    assert result.exit_code == 0
    assert result.output.strip().endswith("feasible")
    missing = str(tmp_path / "missing.json")
    assert runner.invoke(app, ["control", "--reference", missing]).exit_code == 2
