"""Parameter-file schema, JSON round-trip and the synthetic fixture."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from marginbound.calibration.asof import continuous_rate, swap_dv01_per_bp
from marginbound.calibration.parameters import (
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
    assert p.schema_version == 2
    assert p.provenance == "synthetic_fixture"
    assert "synthetic" in p.description
    assert p.equity.basis == "assumption"
    assert p.equity.label == "synthetic assumption"
    assert p.swap_spread.synthetic is True
    assert p.sources == {}
    assert tuple(p.regimes.by_name()) == REGIME_NAMES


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
        sigma = np.asarray(regime.sigma)
        assert np.linalg.eigvalsh(sigma)[0] == pytest.approx(regime.smallest_eigenvalue)
        vol = np.sqrt(252.0 * sigma[3, 3])
        assert p.equity.annual_volatility[name] == pytest.approx(vol)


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


def test_rejects_asymmetric_sigma() -> None:
    data = payload()
    data["regimes"]["calm"]["sigma"][0][3] = 0.002
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)


def test_rejects_wrong_shapes() -> None:
    data = payload()
    data["loadings"] = data["loadings"][:7]
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)
    data = payload()
    data["regimes"]["full"]["node_residual_variance"] = [0.0] * 7
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(data)
    data = payload()
    data["regimes"]["full"]["node_residual_variance"][0] = -1e-9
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
    assert ParameterFile.model_validate(data).equity.basis == "estimate"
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
