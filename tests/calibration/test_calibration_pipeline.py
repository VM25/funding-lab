"""Diagnostics and the end-to-end calibration on a synthetic data directory."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from marginbound.calibration.backtest import Distribution
from marginbound.calibration.cli import app
from marginbound.calibration.diagnostics import (
    clopper_pearson_upper,
    model_excess_kurtosis,
    negative_node_share,
    sd_ratio,
)
from marginbound.calibration.parameters import read_parameters
from marginbound.calibration.pipeline import CalibrationError, load_inputs, run_calibration
from marginbound.calibration.records import read_diagnostics
from marginbound.data.manifest import Manifest, OutputRecord, sha256_file, write_manifest
from marginbound.data.sample import EQUITY_COLUMN, NODE_COLUMNS


def test_clopper_pearson_zero_events() -> None:
    assert clopper_pearson_upper(0, 100_000, 0.95) == pytest.approx(1 - 0.05 ** (1 / 100_000))


def test_model_kurtosis() -> None:
    assert model_excess_kurtosis(Distribution.GAUSSIAN, 3.0, 1) == 0.0
    assert model_excess_kurtosis(Distribution.STUDENT_T, 3.0, 1) is None
    assert model_excess_kurtosis(Distribution.STUDENT_T, 7.0, 5) == pytest.approx(6 / 3 / 5)


def test_sd_ratio() -> None:
    values = np.tile([1.0, -1.0], 30)
    r = sd_ratio(values, 1.0, 1)
    assert r.n_blocks == 60
    assert r.ratio == pytest.approx(np.std(values, ddof=1))


def test_negative_node_share_extremes() -> None:
    loadings = np.full((8, 3), 1e-4)
    sigma = np.eye(4)
    high = negative_node_share(
        np.full(8, 1.0), loadings, sigma, Distribution.GAUSSIAN, 5.0, 1, 2000
    )
    assert high.paths_negative == 0
    low = negative_node_share(
        np.full(8, 1e-12), loadings, sigma, Distribution.STUDENT_T, 5.0, 1, 2000
    )
    # Every node follows the same symmetric walk from zero; it stays positive for 30 steps
    # with probability near C(30, 15) / 2^30 = 0.14, so about 86% of paths go negative.
    assert 0.8 < low.share < 0.92


N_DAYS = 1400


def synthetic_data_dir(root: Path) -> Path:
    rng = np.random.default_rng(42)
    start = date(2018, 4, 3)
    days = [
        start + timedelta(days=i)
        for i in range(N_DAYS * 2)
        if (start + timedelta(days=i)).weekday() < 5
    ]
    days = [d for d in days if d <= date(2025, 12, 31)][-N_DAYS:]
    days[-1] = date(2025, 12, 31)
    days = sorted(set(days))
    n = len(days)
    shape = np.array([[1.0, 1.2, 1.5, 1.7, 1.8, 1.8, 1.7, 1.6]]).T * 5e-4
    slope = np.linspace(-1.0, 1.0, 8)[:, None] * 2e-4
    curve = (np.linspace(-1.0, 1.0, 8) ** 2 - 0.4)[:, None] * 1e-4
    loadings = np.hstack([shape, slope, curve])
    f = rng.standard_t(5.0, (n, 3)) * np.sqrt(3 / 5)
    dz = f @ loadings.T + rng.standard_normal((n, 8)) * 1e-6
    levels = 0.03 + np.cumsum(dz, axis=0)
    equity = 0.01 * rng.standard_t(5.0, n) * np.sqrt(3 / 5) + 0.002 * f[:, 0]
    frame = pl.DataFrame({"date": days, **{c: levels[:, i] for i, c in enumerate(NODE_COLUMNS)}})
    frame = frame.with_columns(
        *[(pl.col(c) - pl.col(c).shift(1)).alias(f"d_{c}") for c in NODE_COLUMNS],
        pl.Series(EQUITY_COLUMN, equity),
        pl.lit(1, dtype=pl.Int64).alias("gap_days"),
    ).slice(1)
    data_dir = root / "data"
    (data_dir / "local").mkdir(parents=True)
    (data_dir / "processed").mkdir(parents=True)
    sample_path = data_dir / "local" / "model_sample.parquet"
    frame.write_parquet(sample_path)
    sofr_path = data_dir / "processed" / "sofr.parquet"
    pl.DataFrame({"date": days, "rate": [0.035] * n}).write_parquet(sofr_path)
    manifest = Manifest()
    for name, path in (
        ("model_sample", sample_path),
        ("sofr", sofr_path),
        ("treasury_zero", sofr_path),
        ("treasury_bills", sofr_path),
    ):
        manifest = manifest.with_output(
            name,
            OutputRecord(
                path=str(path.relative_to(data_dir)),
                sha256=sha256_file(path),
                bytes=path.stat().st_size,
                rows=n,
                first_date=days[0],
                last_date=days[-1],
                columns=(),
                sources=(),
                committed=False,
            ),
        )
    write_manifest(data_dir / "manifest.json", manifest)
    return data_dir


def test_end_to_end_on_synthetic_data(tmp_path: Path) -> None:
    data_dir = synthetic_data_dir(tmp_path)
    result = run_calibration(load_inputs(data_dir), root_seed=5, n_sums=100_000)
    p = result.parameters
    assert p.distribution.selected == "student_t"
    assert len(result.diagnostics.gaussian.rows) == 16
    assert p.regimes.stressed.n_obs == 250
    assert p.swap_spread.synthetic is True
    assert len(result.diagnostics.negative_nodes) == 6
    full = np.asarray(p.regimes.full.sigma)
    assert np.allclose(full[:3, :3], np.eye(3), atol=1e-10)


def test_checksum_mismatch_is_reported(tmp_path: Path) -> None:
    data_dir = synthetic_data_dir(tmp_path)
    pl.DataFrame({"date": [date(2025, 12, 31)], "rate": [0.04]}).write_parquet(
        data_dir / "processed" / "sofr.parquet"
    )
    with pytest.raises(CalibrationError, match="checksum mismatch"):
        load_inputs(data_dir)


def test_cli_run_and_report(tmp_path: Path) -> None:
    data_dir = synthetic_data_dir(tmp_path)
    out_dir = tmp_path / "out"
    runner = CliRunner()
    args = ["run", "--data-dir", str(data_dir), "--out-dir", str(out_dir), "--mc-sums", "100000"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert read_parameters(out_dir / "parameters.json").schema_version == 1
    assert read_diagnostics(out_dir / "diagnostics.json").root_seed > 0
    report = runner.invoke(app, ["report", "--out-dir", str(out_dir)])
    assert report.exit_code == 0
    assert "primary rule" in report.output
    missing = runner.invoke(app, ["report", "--out-dir", str(tmp_path / "none")])
    assert missing.exit_code == 1
