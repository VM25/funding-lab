"""Diagnostics and the end-to-end calibration on synthetic data directories.

Every data directory here is generated in a temporary path; no file under the
repository's data directory is read.
"""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from marginbound.calibration.assumptions import read_assumptions
from marginbound.calibration.backtest import Distribution
from marginbound.calibration.cli import MIN_MC_SUMS, app
from marginbound.calibration.diagnostics import (
    clopper_pearson_upper,
    model_excess_kurtosis,
    negative_node_share,
    sd_ratio,
)
from marginbound.calibration.parameters import read_parameters
from marginbound.calibration.pipeline import (
    CalibrationError,
    EquitySource,
    load_inputs,
    rate_only_changes,
    run_calibration,
)
from marginbound.calibration.records import read_diagnostics
from marginbound.data.manifest import (
    Manifest,
    OutputRecord,
    SourceRecord,
    SourceStatus,
    sha256_file,
    write_manifest,
)
from marginbound.data.sample import BILL_NODES, EQUITY_COLUMN, NODE_COLUMNS, ZERO_NODES
from marginbound.data.sources import SourceId

ASSUMPTIONS = Path(__file__).resolve().parents[2] / "config" / "equity_assumptions.json"


def test_clopper_pearson_zero_events() -> None:
    assert clopper_pearson_upper(0, 100_000, 0.95) == pytest.approx(1 - 0.05 ** (1 / 100_000))


def test_model_kurtosis() -> None:
    assert model_excess_kurtosis(Distribution.GAUSSIAN, 3.0, 1) == 0.0
    assert model_excess_kurtosis(Distribution.STUDENT_T, 3.0, 1) is None
    assert model_excess_kurtosis(Distribution.STUDENT_T, 4.0, 1) is None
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
        np.full(8, 1.0), loadings, sigma, Distribution.GAUSSIAN, 5.0, 1, n_paths=2000
    )
    assert high.paths_negative == 0
    low = negative_node_share(
        np.full(8, 1e-12), loadings, sigma, Distribution.STUDENT_T, 5.0, 1, n_paths=2000
    )
    # Every node follows the same symmetric walk from zero; it stays positive for 30 steps
    # with probability near C(30, 15) / 2^30 = 0.14, so about 86% of paths go negative.
    assert 0.8 < low.share < 0.92


def test_negative_node_share_residuals_add_paths() -> None:
    """A node at 0.1% with zero factor loading turns negative only through its residual:
    with residual sd 0.1% a day, nearly every 30-day path crosses zero."""
    loadings = np.zeros((8, 3))
    nodes = np.full(8, 1.0)
    nodes[0] = 0.001
    residual = np.zeros(8)
    residual[0] = 1e-6
    without = negative_node_share(
        nodes, loadings, np.eye(3), Distribution.GAUSSIAN, 5.0, 2, n_paths=2000
    )
    with_residual = negative_node_share(
        nodes, loadings, np.eye(3), Distribution.GAUSSIAN, 5.0, 2, residual, n_paths=2000
    )
    assert without.paths_negative == 0
    assert with_residual.share > 0.5


N_DAYS = 1400


def _source_record(sid: SourceId) -> SourceRecord:
    return SourceRecord(
        id=sid.value,
        provider=f"Synthetic provider {sid.value}",
        url="https://example.invalid/file.csv",
        raw_file=f"raw/{sid.value}/file.csv",
        retrieved_utc=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        sha256="b" * 64,
        bytes=3,
        licence="synthetic",
        notice="Synthetic notice.",
        citation="Synthetic citation.",
        committed=False,
        status=SourceStatus.VALIDATED,
        raw_redistributable=False,
        derived_publishable=True,
        terms_basis="Synthetic terms.",
    )


def synthetic_data_dir(root: Path, with_equity: bool = True) -> Path:
    """Weekday sample ending 2025-12-31 with a planted three-factor structure."""
    rng = np.random.default_rng(42)
    end = date(2025, 12, 31)
    calendar = (end - timedelta(days=i) for i in range(N_DAYS * 2))
    days = sorted(d for d in calendar if d.weekday() < 5)[-N_DAYS:]
    n = len(days)
    shape = np.array([[1.0, 1.2, 1.5, 1.7, 1.8, 1.8, 1.7, 1.6]]).T * 5e-4
    slope = np.linspace(-1.0, 1.0, 8)[:, None] * 2e-4
    curve = (np.linspace(-1.0, 1.0, 8) ** 2 - 0.4)[:, None] * 1e-4
    loadings = np.hstack([shape, slope, curve])
    f = rng.standard_t(5.0, (n, 3)) * np.sqrt(3 / 5)
    f[700:950] *= 2.0
    dz = f @ loadings.T + rng.standard_normal((n, 8)) * 1e-5
    levels = 0.03 + np.cumsum(dz, axis=0)
    equity = 0.01 * rng.standard_t(5.0, n) * np.sqrt(3 / 5) + 0.002 * f[:, 0]
    equity[200:450] *= 2.5
    level_frame = pl.DataFrame(
        {"date": days, **{c: levels[:, i] for i, c in enumerate(NODE_COLUMNS)}}
    )
    data_dir = root / "data"
    (data_dir / "processed").mkdir(parents=True)
    paths: dict[str, Path] = {}
    paths["treasury_zero"] = data_dir / "processed" / "treasury_zero.parquet"
    level_frame.select("date", *ZERO_NODES).write_parquet(paths["treasury_zero"])
    paths["treasury_bills"] = data_dir / "processed" / "treasury_bills.parquet"
    level_frame.select("date", *BILL_NODES).write_parquet(paths["treasury_bills"])
    paths["sofr"] = data_dir / "processed" / "sofr.parquet"
    pl.DataFrame({"date": days, "rate": [0.035] * n}).write_parquet(paths["sofr"])
    if with_equity:
        frame = level_frame.with_columns(
            *[(pl.col(c) - pl.col(c).shift(1)).alias(f"d_{c}") for c in NODE_COLUMNS],
            pl.Series(EQUITY_COLUMN, equity),
            pl.lit(1, dtype=pl.Int64).alias("gap_days"),
        ).slice(1)
        (data_dir / "local").mkdir(parents=True)
        paths["model_sample"] = data_dir / "local" / "model_sample.parquet"
        frame.write_parquet(paths["model_sample"])
    manifest = Manifest()
    for sid in SourceId:
        manifest = manifest.with_source(_source_record(sid))
    for name, path in paths.items():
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


def _max_array_length(node: Any) -> int:
    if isinstance(node, dict):
        return max((_max_array_length(v) for v in node.values()), default=0)
    if isinstance(node, list):
        return max([len(node), *(_max_array_length(v) for v in node)])
    return 0


def test_end_to_end_estimate(tmp_path: Path) -> None:
    data_dir = synthetic_data_dir(tmp_path)
    inputs = load_inputs(data_dir)
    result = run_calibration(inputs, root_seed=5, n_sums=100_000)
    p = result.parameters
    d = result.diagnostics
    assert p.schema_version == 2 and p.provenance == "calibration"
    assert p.sample.calendar == "rates_and_equity"
    assert p.distribution.selected == "student_t"
    assert p.distribution.nu_bounds == (2.5, 200.0)
    assert p.distribution.estimated_on == ("f1", "f2", "f3", "equity_log_return")
    assert len(d.gaussian.rows) == 16
    assert d.gaussian.holm_p_value_basis == "binomial_exact"
    regimes = p.regimes.by_name()
    assert all(r.window.n_obs == 250 for k, r in regimes.items() if k != "full")
    # Planted windows: equity variance raised on rows 200-449, rate variance on 700-949.
    dates = inputs.changes.sort("date").get_column("date").to_list()
    assert abs(dates.index(regimes["equity_stressed"].window.start) - 200) <= 10
    assert abs(dates.index(regimes["rate_stressed"].window.start) - 700) <= 10
    assert regimes["rate_stressed"].window.selecting_series == "repo_collateral"
    assert regimes["calm"].window.selecting_series == "margin_outflow"
    assert p.swap_spread.synthetic is True
    assert p.equity.basis == "estimate" and p.equity.citation is not None
    assert "not redistributed" in p.equity.citation
    assert set(p.sources) == {s.value for s in SourceId}
    assert len(d.negative_nodes) == 8
    assert len(d.regimes) == 4
    full = np.asarray(p.regimes.full.sigma)
    assert np.allclose(full[:3, :3], np.eye(3), atol=1e-10)
    record = {r.regime: r for r in d.regimes}
    for name, r in record.items():
        nodes = r.nodes
        assert len(nodes.captured_share) == 8
        resid = np.asarray(regimes[name].node_residual_variance) * 1e8
        assert np.allclose(resid, nodes.residual_variance_bp2)
        assert np.all(resid >= 0.0)
    assert record["full"].sd_ratio["f1"] == pytest.approx(1.0)
    assert record["rate_stressed"].sd_ratio["f1"] > 1.5
    assert record["equity_stressed"].sd_ratio["equity_log_return"] > 1.5
    o = p.as_of.overnight
    assert o.r_on == pytest.approx(0.035) and len(o.fixings) == 10
    assert o.r_cc == pytest.approx(365 * np.log1p(0.035 / 360))
    assert date(2025, 12, 31) not in o.fixing_dates
    assert p.as_of.short_spread == pytest.approx(o.r_cc - p.as_of.node_values[0])
    assert all(
        isinstance(k.student_t_model, float) or k.student_t_model == "infinite" for k in d.kurtosis
    )
    params_json = json.loads(json.dumps(p.model_dump(mode="json")))
    diag_json = json.loads(json.dumps(d.model_dump(mode="json")))
    assert _max_array_length(params_json) < 100
    assert _max_array_length(diag_json) < 1000


def test_end_to_end_synthetic_needs_no_equity_file(tmp_path: Path) -> None:
    data_dir = synthetic_data_dir(tmp_path, with_equity=False)
    assert not (data_dir / "local").exists()
    with pytest.raises(CalibrationError, match="model_sample"):
        load_inputs(data_dir, EquitySource.ESTIMATE)
    inputs = load_inputs(data_dir, EquitySource.SYNTHETIC)
    with pytest.raises(CalibrationError, match="assumptions"):
        run_calibration(inputs, root_seed=5, n_sums=100_000)
    assumptions = read_assumptions(ASSUMPTIONS)
    result = run_calibration(inputs, root_seed=5, n_sums=100_000, assumptions=assumptions)
    p = result.parameters
    assert p.sample.calendar == "rates_only"
    assert p.equity.basis == "assumption" and p.equity.label == "synthetic assumption"
    assert p.equity.citation is None
    assert p.distribution.estimated_on == ("f1", "f2", "f3")
    assert SourceId.FRENCH_DAILY_FACTORS.value not in p.sources
    assert "output.model_sample" not in p.input_checksums
    regimes = p.regimes.by_name()
    vols = p.equity.annual_volatility
    assert vols["full"] == pytest.approx(0.20)
    assert vols["equity_stressed"] == pytest.approx(0.40)
    assert vols["rate_stressed"] == pytest.approx(0.20)
    assert vols["calm"] == pytest.approx(0.10)
    assert regimes["equity_stressed"].window.rule == "full_sample"
    assert regimes["equity_stressed"].equity_volatility_multiplier == 2.0
    assert regimes["calm"].window.selecting_series == "swap_margin_outflow"
    for r in regimes.values():
        sigma = np.asarray(r.sigma)
        assert np.all(sigma[:3, 3] == 0.0)
    assert result.diagnostics.test_series == ("swap_margin_outflow", "repo_collateral")


def test_rate_only_changes_drop_incomplete_dates() -> None:
    days = [date(2024, 1, d) for d in (2, 3, 4, 5)]
    zero = pl.DataFrame({"date": days, **{c: [0.01, 0.02, None, 0.04] for c in ZERO_NODES}})
    bills = pl.DataFrame({"date": days, **{c: [0.01, 0.02, 0.03, 0.05] for c in BILL_NODES}})
    from marginbound.data.sources import DateWindow

    changes = rate_only_changes(zero, bills, DateWindow(date(2024, 1, 1), date(2024, 1, 31)))
    assert changes.get_column("date").to_list() == [date(2024, 1, 3), date(2024, 1, 5)]
    assert changes.get_column("gap_days").to_list() == [1, 2]
    assert changes.get_column("d_y5").to_list() == pytest.approx([0.01, 0.02])
    assert changes.get_column("d_z3m").to_list() == pytest.approx([0.01, 0.03])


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
    base = ["run", "--data-dir", str(data_dir), "--out-dir", str(out_dir)]
    too_few = runner.invoke(app, [*base, "--mc-sums", str(MIN_MC_SUMS - 50)])
    assert too_few.exit_code == 2
    result = runner.invoke(app, [*base, "--mc-sums", str(MIN_MC_SUMS)])
    assert result.exit_code == 0, result.output
    assert read_parameters(out_dir / "parameters.json").schema_version == 2
    diagnostics = read_diagnostics(out_dir / "diagnostics.json")
    assert diagnostics.monte_carlo[0].n_sums == MIN_MC_SUMS
    report = runner.invoke(app, ["report", "--out-dir", str(out_dir)])
    assert report.exit_code == 0
    assert "rule in force" in report.output
    assert "original coverage rule" in report.output
    missing = runner.invoke(app, ["report", "--out-dir", str(tmp_path / "none")])
    assert missing.exit_code == 1


def test_cli_synthetic_source(tmp_path: Path) -> None:
    data_dir = synthetic_data_dir(tmp_path, with_equity=False)
    out_dir = tmp_path / "out"
    runner = CliRunner()
    args = [
        "run",
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(out_dir),
        "--equity-source",
        "synthetic",
        "--assumptions",
        str(ASSUMPTIONS),
        "--mc-sums",
        str(MIN_MC_SUMS),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert read_parameters(out_dir / "parameters.json").equity.basis == "assumption"
    missing = runner.invoke(app, [*args[:-4], "--assumptions", str(tmp_path / "none.json")])
    assert missing.exit_code == 1
    estimate = runner.invoke(app, args[:5])
    assert estimate.exit_code == 1
