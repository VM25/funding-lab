"""Closed-form thresholds of the reference configuration (synthetic parameter fixture).

Equity call: 0.20 + 0.10 = 0.30 per 1% rise. Rate call: 60 x 0.000447427 = 0.0268456 per
bp fall of the 5-year node.
"""

import pytest
from sizing_testing import control_config, named_scenario, reference_config, synthetic_parameters

from marginbound.sizing.model import SizingOptions, prepare_book
from marginbound.sizing.thresholds import BEFORE_ONSET, FROM_ONSET, ThresholdRow, thresholds

RATE_CALL = 0.026845634074580085


def _rows(name: str, control: bool = False, standby: float = 5.0) -> dict[str, ThresholdRow]:
    config = control_config() if control else reference_config()
    book = prepare_book(config, synthetic_parameters(), SizingOptions(standby_limit=standby))
    return {row.timing: row for row in thresholds(book, named_scenario(name, standby))}


def test_sizing_normal_resources_with_the_cap_binding() -> None:
    """10 + min(60 - 40, 39 x 0.95 = 37.05) + 5 = 35: 35 / 0.30 = 116.67% and
    35 / 0.0268456 = 1,303.75 bp."""
    row = _rows("normal")[BEFORE_ONSET]
    assert row.resources.free_cash == 10.0
    assert row.resources.uncommitted == pytest.approx(20.0)
    assert row.resources.standby == pytest.approx(5.0)
    assert row.equity_rise_pct == pytest.approx(35.0 / 0.30)
    assert row.rate_fall_bp == pytest.approx(35.0 / RATE_CALL)
    assert row.equity_fall_pct is None and row.rate_rise_bp is None


@pytest.mark.parametrize(
    ("name", "cash", "standby"), [("tightened", 2.0, 5.0), ("severe", 0.0, 3.0)]
)
def test_sizing_resources_from_onset(name: str, cash: float, standby: float) -> None:
    """Tightened: 10 - 0.5 x 16 = 2 cash, no availability, standby 5: total 7, 23.33%.
    Severe: 0.75 x 16 = 12 takes the 10 of cash and 2 of standby: total 3, 10%."""
    row = _rows(name)[FROM_ONSET]
    total = cash + standby
    assert row.resources.free_cash == pytest.approx(cash)
    assert row.resources.uncommitted == 0.0
    assert row.resources.standby == pytest.approx(standby)
    assert row.equity_rise_pct == pytest.approx(total / 0.30)
    assert row.rate_fall_bp == pytest.approx(total / RATE_CALL)
    assert row.onset_unmet == 0.0


def test_sizing_control_book_thresholds_are_in_the_other_direction() -> None:
    row = _rows("normal", control=True)[BEFORE_ONSET]
    assert row.config == "control"
    assert row.equity_rise_pct is None
    assert row.equity_fall_pct == pytest.approx(35.0 / 0.30)
    assert row.rate_rise_bp == pytest.approx(35.0 / RATE_CALL)


@pytest.mark.parametrize(("standby", "unmet"), [(5.0, 1.0), (0.0, 6.0)])
def test_sizing_complete_withdrawal_leaves_no_resources(standby: float, unmet: float) -> None:
    """16.00 due on day 5 against 10.00 of cash and the standby: the unmet amount is
    recorded and the resources from onset are zero."""
    row = _rows("complete_withdrawal", standby=standby)[FROM_ONSET]
    assert row.onset_unmet == pytest.approx(unmet)
    assert row.resources.total == 0.0
    assert row.standby_limit == standby
