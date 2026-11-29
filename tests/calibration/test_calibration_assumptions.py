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
    synthetic_omega,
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


def test_omega_from_assumptions() -> None:
    """Node block kept; equity variance (0.2 * 2)^2 / 252; with rho = 0.3 on f1 the
    projected factor covariance of the equity return is 0.3 sd(f1) sd(e), the other
    factor covariances are zero, and the node covariances are ``L a``."""
    data = raw()
    data["correlation_with_rate_factors"]["f1"]["value"] = 0.3
    a = EquityAssumptions.model_validate(data)
    rng = np.random.default_rng(4)
    loadings = rng.standard_normal((8, 3)) * 1e-4
    rates = loadings @ np.diag([2.25, 1.0, 0.5]) @ loadings.T + np.eye(8) * 1e-10
    omega = synthetic_omega(rates, loadings, a, "equity_stressed")
    daily = 0.4 / np.sqrt(252.0)
    assert omega.shape == (9, 9)
    assert np.array_equal(omega[:8, :8], rates)
    assert omega[8, 8] == pytest.approx(daily**2)
    assert np.array_equal(omega[8, :8], omega[:8, 8])
    p = np.linalg.solve(loadings.T @ loadings, loadings.T)
    factor_cov = p @ rates @ p.T
    cross = p @ omega[:8, 8]
    assert cross[0] == pytest.approx(0.3 * np.sqrt(factor_cov[0, 0]) * daily, rel=1e-10)
    assert cross[1:] == pytest.approx([0.0, 0.0], abs=1e-12 * abs(cross[0]))
    assert np.linalg.eigvalsh(omega)[0] > 0.0
    with pytest.raises(AssumptionError):
        synthetic_omega(rates[:7, :7], loadings, a, "full")
    with pytest.raises(AssumptionError):
        a.multiplier("unknown")


def test_committed_assumptions_give_zero_cross_covariance() -> None:
    a = read_assumptions(CONFIG)
    loadings = np.eye(8)[:, :3] * 1e-4
    omega = synthetic_omega(np.eye(8) * 1e-8, loadings, a, "calm")
    assert np.all(omega[8, :8] == 0.0)
    assert omega[8, 8] == pytest.approx(0.1**2 / 252.0)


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
