"""Parameter-file schema, JSON round-trip and the synthetic fixture."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from marginbound.calibration.asof import continuous_rate, swap_dv01_per_bp
from marginbound.calibration.mixing import truncated_mixing
from marginbound.calibration.parameters import (
    INNOVATION_COMPONENTS,
    REGIME_NAMES,
    ParameterFile,
    ParameterFileError,
    parameter_json,
    read_parameters,
    write_parameters,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "parameters_synthetic.json"


def fixture() -> ParameterFile:
    return read_parameters(FIXTURE)


def payload() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(parameter_json(fixture()))
    return data


def test_fixture_is_valid_and_labelled_synthetic() -> None:
    p = fixture()
    assert p.schema_version == 4
    assert p.provenance == "synthetic_fixture"
    assert "synthetic" in p.description
    assert p.equity.basis == "assumption"
    assert p.equity.label == "synthetic assumption"
    assert p.swap_spread.synthetic is True
    assert p.sources == {}
    assert tuple(p.regimes.by_name()) == REGIME_NAMES
    assert p.innovation_components == INNOVATION_COMPONENTS
    for regime in p.regimes.by_name().values():
        assert regime.window_range.node == "d_y5"
        assert regime.window_range.equity_largest is None
    assert p.distribution.tail.estimated_on == ("repo_collateral",)


def test_fixture_is_internally_consistent() -> None:
    p = fixture()
    o = p.as_of.overnight
    assert o.r_on == pytest.approx(float(np.median(o.fixings)))
    assert o.r_cc == pytest.approx(continuous_rate(o.r_on), rel=1e-15)
    nodes = np.asarray(p.as_of.node_values)
    assert p.as_of.short_spread == pytest.approx(o.r_cc - nodes[0], rel=1e-12)
    dv01, factors = swap_dv01_per_bp(nodes, p.swap_spread.long_spread, p.as_of.short_spread)
    assert p.as_of.swap_dv01_per_bp == pytest.approx(dv01, rel=1e-14)
    assert p.as_of.swap_discount_factors == pytest.approx(tuple(factors), rel=1e-14)
    for name, regime in p.regimes.by_name().items():
        omega = np.asarray(regime.omega)
        assert omega.shape == (9, 9)
        assert np.linalg.eigvalsh(omega)[0] == pytest.approx(regime.smallest_eigenvalue)
        vol = np.sqrt(252.0 * omega[8, 8])
        assert p.equity.annual_volatility[name] == pytest.approx(vol)
        r = regime.window_range
        assert r.node_smallest < 0.0 < r.node_largest
    tail = p.distribution.tail
    m = truncated_mixing(tail.nu, tail.mixing.truncation_quantile)
    assert tail.mixing.truncation_point == m.truncation_point
    assert tail.mixing.scale_adjustment == m.scale_adjustment
    assert tail.interval.lower <= tail.nu <= tail.interval.upper
    assert p.distribution.adequacy.nu == tail.nu
    loadings = np.asarray(p.factors.loadings)
    full = np.asarray(p.regimes.full.omega)
    share = np.sum(loadings**2, axis=1) / np.diag(full)[:8]
    assert p.factors.captured_share == pytest.approx(tuple(share), rel=1e-12)
    cov = np.asarray(p.factors.covariance)
    assert np.linalg.eigvalsh(cov)[0] == pytest.approx(p.factors.smallest_eigenvalue)


def test_json_round_trip(tmp_path: Path) -> None:
    original = fixture()
    path = tmp_path / "parameters.json"
    write_parameters(path, original)
    restored = read_parameters(path)
    assert restored == original
    assert parameter_json(restored) == path.read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8") == FIXTURE.read_text(encoding="utf-8")


def test_swap_spread_is_flagged_synthetic() -> None:
    data = payload()
    assert data["swap_spread"]["synthetic"] is True
    data["swap_spread"]["synthetic"] = False
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)


def test_rejects_asymmetric_omega() -> None:
    data = payload()
    data["regimes"]["calm"]["omega"][0][8] = 0.002
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)
    data = payload()
    data["factors"]["covariance"][0][3] = 0.002
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)


def _set_nu(data: dict[str, Any], nu: float) -> None:
    tail = data["distribution"]["tail"]
    tail["nu"] = nu
    tail["interval"].update(lower=min(nu, tail["interval"]["lower"]))
    tail["interval"].update(upper=max(nu, tail["interval"]["upper"]))
    data["distribution"]["adequacy"]["nu"] = nu


MUTATIONS: dict[str, Callable[[dict[str, Any]], None]] = {
    "short_loadings": lambda d: d["factors"].update(loadings=d["factors"]["loadings"][:7]),
    "omega_8x8": lambda d: d["regimes"]["full"].update(
        omega=[row[:8] for row in d["regimes"]["full"]["omega"][:8]]
    ),
    "short_captured_share": lambda d: d["factors"].update(captured_share=[1.0] * 7),
    "inverted_window_range": lambda d: d["regimes"]["calm"]["window_range"].update(
        node_largest=-0.004
    ),
    "other_range_node": lambda d: d["regimes"]["calm"]["window_range"].update(node="d_y10"),
    "equity_range_on_assumption": lambda d: d["regimes"]["calm"]["window_range"].update(
        equity_largest=0.1, equity_smallest=-0.1
    ),
    "one_equity_bound": lambda d: d["regimes"]["calm"]["window_range"].update(equity_largest=0.1),
    "regime_nu": lambda d: d["regimes"]["calm"].update(nu=4.0),
    "all_node_extremes": lambda d: d.update(
        sample_extremes={"node_largest": [0.003] * 8, "node_smallest": [-0.003] * 8}
    ),
    "nu_above_bound": lambda d: _set_nu(d, 250.0),
    "nu_at_two": lambda d: _set_nu(d, 2.0),
    "nu_outside_interval": lambda d: d["distribution"]["tail"].update(nu=6.0),
    "inverted_interval": lambda d: d["distribution"]["tail"]["interval"].update(lower=6.0),
    "adequacy_at_other_nu": lambda d: d["distribution"]["adequacy"].update(nu=3.0),
    "adequacy_outcome": lambda d: d["distribution"]["adequacy"].update(outcome="limitation"),
    "rejected_outcome": lambda d: d["distribution"]["rejected_alternative"]["coverage"].update(
        outcome="adequate"
    ),
    "coverage_rule_mismatch": lambda d: d["distribution"]["coverage_rule"].update(
        student_t_holm_rejections=2
    ),
    "no_basis_series": lambda d: d["distribution"]["tail"].update(estimated_on=[]),
    "volatility_mismatch": lambda d: d["regimes"]["calm"].update(annual_equity_volatility=0.5),
    "scale_adjustment_one": lambda d: d["distribution"]["tail"]["mixing"].update(
        scale_adjustment=1.0
    ),
    "zero_quantile": lambda d: d["distribution"]["tail"]["mixing"].update(truncation_quantile=0.0),
    "eight_components": lambda d: d.update(innovation_components=list(INNOVATION_COMPONENTS[:8])),
    "residual_block": lambda d: d["regimes"]["full"].update(node_residual_variance=[0.0] * 8),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_rejects_wrong_shapes_and_values(name: str) -> None:
    data = payload()
    MUTATIONS[name](data)
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)


def test_selected_must_follow_the_rule_in_force() -> None:
    data = payload()
    data["distribution"]["selected"] = "gaussian"
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)


def test_equity_basis_requirements() -> None:
    data = payload()
    data["equity"]["sensitivity"] = None
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)
    data = payload()
    data["equity"]["basis"] = "estimate"
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)
    data = payload()
    data["regimes"]["calm"]["equity_volatility_multiplier"] = None
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)


def test_estimate_block_needs_citation() -> None:
    data = payload()
    equity = data["equity"]
    equity.update(
        basis="estimate",
        label="estimate from data",
        volatility_multipliers=None,
        sensitivity=None,
        source_id="src",
        download_date="2026-11-28",
        source_sha256="a" * 64,
        citation="Only derived statistics are published.",
    )
    for regime in data["regimes"].values():
        regime["equity_volatility_multiplier"] = None
        regime["window_range"].update(equity_largest=0.09, equity_smallest=-0.12)
    assert ParameterFile.model_validate(data).equity.basis == "estimate"
    data["regimes"]["calm"]["window_range"].update(equity_largest=None, equity_smallest=None)
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)
    data["regimes"]["calm"]["window_range"].update(equity_largest=0.09, equity_smallest=-0.12)
    equity["citation"] = None
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)


def test_read_errors(tmp_path: Path) -> None:
    with pytest.raises(ParameterFileError):
        read_parameters(tmp_path / "missing.json")
    path = tmp_path / "bad.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ParameterFileError):
        read_parameters(path)
