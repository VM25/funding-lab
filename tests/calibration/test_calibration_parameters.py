"""Parameter-file schema and JSON round-trip."""

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from marginbound.calibration.parameters import (
    AsOfParameters,
    CoverageRuleSummary,
    DistributionParameters,
    InputChecksum,
    LikelihoodRatioSummary,
    ParameterFile,
    ParameterFileError,
    RegimeCovariance,
    Regimes,
    SampleDescriptor,
    SourceNote,
    SwapSpreadAssumption,
    parameter_json,
    read_parameters,
    write_parameters,
)

SIGMA = (
    (1.0, 0.0, 0.0, 0.0013),
    (0.0, 1.0, 0.0, -0.0001),
    (0.0, 0.0, 1.0, -0.0005),
    (0.0013, -0.0001, -0.0005, 0.000162),
)


def regime(start: date, end: date, n: int) -> RegimeCovariance:
    return RegimeCovariance(start=start, end=end, n_obs=n, sigma=SIGMA, smallest_eigenvalue=1.6e-4)


def parameters() -> ParameterFile:
    return ParameterFile(
        sample=SampleDescriptor(
            window_start=date(2018, 4, 3),
            window_end=date(2025, 12, 31),
            first_change_date=date(2018, 4, 4),
            last_change_date=date(2025, 12, 31),
            n_changes=1933,
            max_gap_days=4,
        ),
        input_checksums={"source.x": InputChecksum(path="raw/x.csv", sha256="a" * 64)},
        node_maturities_years=(0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0),
        loadings=tuple((1e-4 * (i + 1), -2e-5, 1e-5 / 3.0) for i in range(8)),
        explained_variance=(0.84, 0.09, 0.045),
        regimes=Regimes(
            full=regime(date(2018, 4, 4), date(2025, 12, 31), 1933),
            stressed=regime(date(2020, 2, 27), date(2021, 2, 25), 250),
            calm=regime(date(2019, 2, 22), date(2020, 2, 21), 250),
        ),
        distribution=DistributionParameters(
            selected="student_t",
            nu=3.1725845614895,
            nu_at_bound=False,
            log_likelihood_gain=1371.9,
            primary_rule=LikelihoodRatioSummary(
                statistic=2743.8, p_value=0.0, critical_value=2.7055, gaussian_rejected=True
            ),
            coverage_rule=CoverageRuleSummary(
                outcome="student_t_not_rejected", selected="student_t", limitation=False
            ),
        ),
        as_of=AsOfParameters(
            as_of=date(2025, 12, 31),
            node_values=(0.0365, 0.0356, 0.0351, 0.0347, 0.0352, 0.0371, 0.0394, 0.0426),
            sofr_fixing=0.0387,
            short_spread=0.0022,
            swap_discount_factors=(0.97, 0.94, 0.91, 0.87, 0.84),
            swap_dv01_per_bp=0.0272,
        ),
        swap_spread=SwapSpreadAssumption(
            long_spread=-0.0025, long_from_years=1.0, short_to_years=0.25, description="synthetic"
        ),
        equity_parameter_basis="estimate",
        sources={"x": SourceNote(provider="p", citation="c", notice="n")},
    )


def test_json_round_trip(tmp_path: Path) -> None:
    original = parameters()
    path = tmp_path / "parameters.json"
    write_parameters(path, original)
    restored = read_parameters(path)
    assert restored == original
    assert parameter_json(restored) == path.read_text(encoding="utf-8")


def test_swap_spread_is_flagged_synthetic() -> None:
    payload = json.loads(parameter_json(parameters()))
    assert payload["swap_spread"]["synthetic"] is True
    payload["swap_spread"]["synthetic"] = False
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(payload)


def test_rejects_asymmetric_sigma() -> None:
    bad = [list(row) for row in SIGMA]
    bad[0][3] = 0.002
    with pytest.raises(ValidationError):
        RegimeCovariance(
            start=date(2020, 1, 1),
            end=date(2020, 12, 31),
            n_obs=250,
            sigma=tuple(tuple(r) for r in bad),
            smallest_eigenvalue=1e-4,
        )


def test_rejects_wrong_loadings_shape() -> None:
    payload = json.loads(parameter_json(parameters()))
    payload["loadings"] = payload["loadings"][:7]
    with pytest.raises(ValidationError):
        ParameterFile.model_validate(payload)


def test_read_errors(tmp_path: Path) -> None:
    with pytest.raises(ParameterFileError):
        read_parameters(tmp_path / "missing.json")
    path = tmp_path / "bad.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ParameterFileError):
        read_parameters(path)
