"""Declared synthetic equity assumptions."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from marginbound.calibration.assumptions import (
    AssumptionError,
    EquityAssumptions,
    read_assumptions,
    synthetic_innovation_covariance,
)

CONFIG = Path(__file__).resolve().parents[2] / "config" / "equity_assumptions.json"


def raw() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(CONFIG.read_text(encoding="utf-8"))
    return data


def test_committed_assumptions() -> None:
    a = read_assumptions(CONFIG)
    assert a.annual_volatility.value == 0.20
    assert a.correlations().tolist() == [0.0, 0.0, 0.0]
    assert a.multiplier("full") == 1.0
    assert a.multiplier("equity_stressed") == 2.0
    assert a.multiplier("rate_stressed") == 1.0
    assert a.multiplier("calm") == 0.5
    assert (
        a.sensitivity_ranges.annual_volatility.low,
        a.sensitivity_ranges.annual_volatility.high,
    ) == (0.15, 0.30)
    assert (a.sensitivity_ranges.correlation.low, a.sensitivity_ranges.correlation.high) == (
        -0.3,
        0.3,
    )


def test_every_value_is_labelled_synthetic() -> None:
    def labels(node: Any) -> list[str]:
        if isinstance(node, dict):
            found = [node["label"]] if "value" in node or "low" in node else []
            return found + [x for v in node.values() for x in labels(v)]
        return []

    found = labels(raw())
    assert len(found) == 1 + 3 + 3 + 2
    assert set(found) == {"synthetic assumption"}


def test_covariance_from_assumptions() -> None:
    """Daily sd 0.2 * 2 / sqrt(252); with rho = 0.3 on f1 and sd(f1) = 1.5 the covariance
    is 0.3 * 1.5 * 0.4 / sqrt(252)."""
    data = raw()
    data["correlation_with_rate_factors"]["f1"]["value"] = 0.3
    a = EquityAssumptions.model_validate(data)
    factor = np.diag([2.25, 1.0, 1.0])
    sigma = synthetic_innovation_covariance(factor, a, "equity_stressed")
    daily = 0.4 / np.sqrt(252.0)
    assert sigma[3, 3] == pytest.approx(daily**2)
    assert sigma[0, 3] == pytest.approx(0.3 * 1.5 * daily) and sigma[3, 0] == sigma[0, 3]
    assert sigma[1, 3] == 0.0
    assert np.array_equal(sigma[:3, :3], factor)
    with pytest.raises(AssumptionError):
        synthetic_innovation_covariance(np.eye(2), a, "full")
    with pytest.raises(AssumptionError):
        a.multiplier("unknown")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("annual_volatility", "value"), 0.5),
        (("annual_volatility", "label"), "estimate"),
        (("correlation_with_rate_factors", "f2", "value"), 0.5),
        (("regime_volatility_multipliers", "calm", "value"), 0.0),
    ],
)
def test_invalid_assumptions(path: tuple[str, ...], value: object, tmp_path: Path) -> None:
    data = raw()
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(AssumptionError):
        read_assumptions(bad)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AssumptionError):
        read_assumptions(tmp_path / "none.json")
