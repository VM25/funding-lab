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
from scipy import integrate, stats
from typer.testing import CliRunner

from marginbound.calibration.assumptions import read_assumptions
from marginbound.calibration.backtest import Distribution
from marginbound.calibration.cli import MIN_MC_SUMS, app
from marginbound.calibration.diagnostics import (
    clopper_pearson_upper,
    model_excess_kurtosis,
    sd_ratio,
    simulate_path_summary,
)
from marginbound.calibration.mixing import truncated_mixing
from marginbound.calibration.parameters import (
    INNOVATION_COMPONENTS,
    NODE_COMPONENTS,
    read_parameters,
)
from marginbound.calibration.pipeline import (
    CalibrationError,
    EquitySource,
    load_inputs,
    rate_only_changes,
    run_calibration,
)
from marginbound.calibration.records import read_diagnostics
from marginbound.calibration.student_t import fit_student_t, t_log_likelihood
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


def _omega(node_sd: float, equity_sd: float) -> np.ndarray:
    """Nine-dimensional covariance: every node moves together with standard deviation
    ``node_sd``; the equity return is independent."""
    omega = np.zeros((9, 9))
    omega[:8, :8] = node_sd**2 * (0.999 * np.ones((8, 8)) + 0.001 * np.eye(8))
    omega[8, 8] = equity_sd**2
    return omega


def test_path_summary_negative_nodes() -> None:
    mixing = truncated_mixing(5.0)
    omega = _omega(1e-4, 0.01)
    high = simulate_path_summary(
        np.full(8, 1.0), omega, Distribution.GAUSSIAN, mixing, 1, 5, (-1.0, 1.0), None, 2000
    )
    assert high.paths_negative == 0 and high.equity is None
    low = simulate_path_summary(
        np.full(8, 1e-12), omega, Distribution.STUDENT_T, mixing, 1, 5, (-1.0, 1.0), None, 2000
    )
    # Every node follows nearly the same symmetric walk from zero; it stays positive for
    # 30 steps with probability near C(30, 15) / 2^30 = 0.14.
    assert 0.8 < low.paths_negative / low.n_paths < 0.95


def test_path_summary_beyond_sample() -> None:
    """With bounds at the one-day 1% and 99% Gaussian quantiles, a 30-day Gaussian path
    stays inside with probability 0.98^30 = 0.545 for each component; the Student-t with
    the same covariance has more paths beyond the bounds."""
    mixing = truncated_mixing(3.0)
    omega = _omega(5e-4, 0.01)
    z = 2.3263478740408408
    node = (-z * 5e-4, z * 5e-4)
    equity = (-z * 0.01, z * 0.01)
    gauss = simulate_path_summary(
        np.full(8, 1.0), omega, Distribution.GAUSSIAN, mixing, 3, 5, node, equity, 20_000
    )
    assert gauss.equity is not None
    expected = 1.0 - 0.98**30
    for counts in (gauss.node, gauss.equity):
        assert abs(counts.beyond / 20_000 - expected) < 0.015
        assert counts.beyond <= counts.above + counts.below
        assert abs(counts.above - counts.below) < 0.05 * counts.beyond
    # Node and equity are independent here, so a path stays inside both ranges with
    # probability 0.98^60.
    assert abs(gauss.paths_beyond_any / 20_000 - (1.0 - 0.98**60)) < 0.015
    assert max(gauss.node.beyond, gauss.equity.beyond) <= gauss.paths_beyond_any
    assert gauss.paths_beyond_any <= gauss.node.beyond + gauss.equity.beyond
    far = (-5.0 * 0.01, 5.0 * 0.01)
    student = simulate_path_summary(
        np.full(8, 1.0), omega, Distribution.STUDENT_T, mixing, 3, 5, node, far, 20_000
    )
    assert student.equity is not None

    def tail(w: float) -> float:
        z = 5.0 * np.sqrt(w * mixing.scale_adjustment / mixing.nu)
        return float(2.0 * stats.norm.sf(z) * stats.chi2.pdf(w, mixing.nu))

    lower = mixing.truncation_point
    day = sum(
        integrate.quad(tail, a, b, limit=200)[0]
        for a, b in ((lower, 1.0), (1.0, 10.0), (10.0, np.inf))
    ) / (1.0 - mixing.truncation_quantile)
    path = 1.0 - (1.0 - day) ** 30
    se = np.sqrt(path * (1.0 - path) / 20_000)
    assert abs(student.equity.beyond / 20_000 - path) < 5.0 * se
    gauss_far = simulate_path_summary(
        np.full(8, 1.0), omega, Distribution.GAUSSIAN, mixing, 3, 5, node, far, 20_000
    )
    assert gauss_far.equity is not None and gauss_far.equity.beyond <= 3
    with pytest.raises(ValueError):
        simulate_path_summary(
            np.full(8, 1.0), omega[:8, :8], Distribution.GAUSSIAN, mixing, 3, 5, node, None
        )
    with pytest.raises(ValueError):
        simulate_path_summary(
            np.full(8, 1.0), omega, Distribution.GAUSSIAN, mixing, 3, 5, (1.0, -1.0), None
        )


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
    assert p.schema_version == 4 and d.schema_version == 4
    assert p.provenance == "calibration"
    assert p.sample.calendar == "rates_and_equity"
    assert p.distribution.selected == "student_t"
    assert p.distribution.nu_bounds == (2.5, 200.0)
    lr9 = p.distribution.likelihood_ratio_rule
    lr4 = p.distribution.likelihood_ratio_four_dimensional
    assert lr9.components == INNOVATION_COMPONENTS
    assert lr4.components == ("f1", "f2", "f3", "equity_log_return")
    assert lr9.gaussian_rejected and lr9.statistic > lr9.critical_value
    assert lr9.statistic == pytest.approx(2.0 * lr9.log_likelihood_gain)
    assert d.likelihood_ratio.lr_statistic == lr9.statistic
    assert d.likelihood_ratio_four_dimensional.lr_statistic == lr4.statistic
    assert len(d.gaussian.rows) == 16
    assert d.gaussian.holm_p_value_basis == "binomial_exact"
    changes = inputs.changes.sort("date")
    x = changes.select(*[f"d_{c}" for c in NODE_COLUMNS], EQUITY_COLUMN).to_numpy()
    # The shared nu is the bivariate fit on the margin outflow (simple equity return)
    # and the repo-pool value change, with their sample covariance.
    dv01 = p.as_of.swap_dv01_per_bp
    outflow = 30.0 * np.expm1(x[:, 8]) - dv01 * x[:, 5] * 1e4
    repo = -25.0 * 4.5 * x[:, 5] - 20.0 * 8.2 * x[:, 7]
    exposures = np.column_stack([outflow, repo])
    exposure_fit = fit_student_t(exposures, np.cov(exposures, rowvar=False))
    tail = p.distribution.tail
    assert tail.nu == pytest.approx(exposure_fit.nu, rel=1e-9)
    assert tail.log_likelihood == pytest.approx(exposure_fit.log_likelihood, rel=1e-12)
    assert tail.estimated_on == ("margin_outflow", "repo_collateral")
    assert tail.n_obs == x.shape[0]
    assert "margin outflow" in tail.basis
    m = truncated_mixing(tail.nu)
    assert tail.mixing.truncation_point == m.truncation_point
    assert tail.mixing.scale_adjustment == m.scale_adjustment
    lo, hi = tail.interval.lower, tail.interval.upper
    assert lo < tail.nu < hi and not tail.interval.lower_at_bound
    drop = 0.5 * stats.chi2.ppf(0.95, 1)
    cov2 = np.cov(exposures, rowvar=False)
    for end in (lo, hi):
        ll = t_log_likelihood(exposures, cov2, end)
        assert ll == pytest.approx(exposure_fit.log_likelihood - drop, abs=1e-6)
    assert d.tail.fit.nu == tail.nu and d.tail.interval.upper == hi
    # Adequacy at the shared nu; the nine-series value is the rejected alternative.
    nine = fit_student_t(x, np.cov(x, rowvar=False))
    assert lr9.nu == pytest.approx(nine.nu, rel=1e-9)
    assert p.distribution.adequacy.nu == tail.nu
    assert d.adequacy.coverage.rows == d.student_t_coverage.rows
    assert d.adequacy.outcome == ("limitation" if d.adequacy.coverage.any_rejected else "adequate")
    assert p.distribution.adequacy.holm_rejections == d.adequacy.coverage.holm_rejections
    rejected = p.distribution.rejected_alternative
    assert rejected.coverage.nu == lr9.nu and rejected.estimated_on == INNOVATION_COMPONENTS
    assert d.rejected_alternative.nu == lr9.nu
    assert len(d.rejected_alternative.coverage.rows) == 16
    assert rejected.coverage.holm_rejections == d.rejected_alternative.coverage.holm_rejections
    assert {mc.sample for mc in d.monte_carlo} == {
        "full",
        "nine_series",
        "first_half",
        "second_half",
    }
    assert [mc.nu for mc in d.monte_carlo[:2]] == [tail.nu, lr9.nu]
    regimes = p.regimes.by_name()
    assert all(r.window.n_obs == 250 for k, r in regimes.items() if k != "full")
    # Planted windows: equity variance raised on rows 200-449, rate variance on 700-949.
    dates = changes.get_column("date").to_list()
    assert abs(dates.index(regimes["equity_stressed"].window.start) - 200) <= 10
    assert abs(dates.index(regimes["rate_stressed"].window.start) - 700) <= 10
    assert regimes["rate_stressed"].window.selecting_series == "repo_collateral"
    assert regimes["calm"].window.selecting_series == "margin_outflow"
    for r in regimes.values():
        start = dates.index(r.window.start)
        window = x[start : start + r.window.n_obs]
        omega = np.asarray(r.omega)
        # Omega reproduces every variance and covariance of the window exactly.
        assert np.allclose(omega, np.cov(window, rowvar=False), rtol=1e-12, atol=0.0)
        assert r.smallest_eigenvalue == pytest.approx(np.linalg.eigvalsh(omega)[0], rel=1e-9)
        wr = r.window_range
        assert wr.node == "d_y5"
        assert (wr.node_smallest, wr.node_largest) == (window[:, 5].min(), window[:, 5].max())
        assert (wr.equity_smallest, wr.equity_largest) == (window[:, 8].min(), window[:, 8].max())
        assert r.annual_equity_volatility == pytest.approx(np.sqrt(252.0 * omega[8, 8]))
    full = np.asarray(p.regimes.full.omega)
    cov4 = np.asarray(p.factors.covariance)
    assert np.allclose(cov4[:3, :3], np.eye(3), atol=1e-10)
    loadings = np.asarray(p.factors.loadings)
    assert np.allclose(np.sum(loadings**2, axis=1) / np.diag(full)[:8], p.factors.captured_share)
    assert p.swap_spread.synthetic is True
    assert p.equity.basis == "estimate" and p.equity.citation is not None
    assert "not redistributed" in p.equity.citation
    assert set(p.sources) == {s.value for s in SourceId}
    assert len(d.paths) == 8
    assert all(r.equity is not None and r.node.component == "d_y5" for r in d.paths)
    assert all(r.n_paths == 100_000 and r.horizon_days == 30 for r in d.paths)
    assert all(r.nu == tail.nu for r in d.paths)
    for path in d.paths:
        wr = regimes[path.regime].window_range
        assert path.equity is not None
        assert (path.node.window_smallest, path.node.window_largest) == (
            wr.node_smallest,
            wr.node_largest,
        )
        assert (path.equity.window_smallest, path.equity.window_largest) == (
            wr.equity_smallest,
            wr.equity_largest,
        )
        assert max(path.node.paths_beyond, path.equity.paths_beyond) <= path.paths_beyond_any
        assert path.share_beyond_any == path.paths_beyond_any / path.n_paths
    assert d.tail.mixing.scale_adjustment < d.tail.mixing.untruncated_scale_adjustment
    assert len(d.regimes) == 4
    record = {r.regime: r for r in d.regimes}
    for name, rec in record.items():
        assert len(rec.captured_share) == 8
        assert rec.window_range.node_largest == regimes[name].window_range.node_largest
        start = dates.index(regimes[name].window.start)
        window = x[start : start + regimes[name].window.n_obs]
        window_fit = fit_student_t(window, np.cov(window, rowvar=False))
        assert rec.window_likelihood_ratio.nu == pytest.approx(window_fit.nu, rel=1e-9)
    assert record["full"].sd_ratio["d_y5"] == pytest.approx(1.0)
    assert record["rate_stressed"].sd_ratio["d_y5"] > 1.5
    assert record["equity_stressed"].sd_ratio["equity_log_return"] > 1.5
    sd = {(q.series, q.horizon_days): q.ratio for q in d.sd_ratios}
    assert {h for _, h in sd} == {1, 5, 30}
    # The repo series is linear in the node changes, so its one-day model standard
    # deviation from Omega equals the sample standard deviation.
    assert sd[("repo_collateral", 1)] == pytest.approx(1.0, rel=1e-12)
    o = p.as_of.overnight
    assert o.r_on == pytest.approx(0.035) and len(o.fixings) == 10
    assert o.r_cc == pytest.approx(365 * np.log1p(0.035 / 360))
    assert date(2025, 12, 31) not in o.fixing_dates
    assert p.as_of.short_spread == pytest.approx(o.r_cc - p.as_of.node_values[0])
    assert all(np.isfinite(k.student_t_truncated_model) for k in d.kurtosis)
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
    assert p.schema_version == 4
    assert p.sample.calendar == "rates_only"
    assert p.equity.basis == "assumption" and p.equity.label == "synthetic assumption"
    assert p.equity.citation is None
    assert p.distribution.likelihood_ratio_rule.components == NODE_COMPONENTS
    assert p.distribution.likelihood_ratio_four_dimensional.components == ("f1", "f2", "f3")
    assert SourceId.FRENCH_DAILY_FACTORS.value not in p.sources
    assert "output.model_sample" not in p.input_checksums
    regimes = p.regimes.by_name()
    assert all(r.window_range.equity_largest is None for r in regimes.values())
    vols = p.equity.annual_volatility
    assert vols["full"] == pytest.approx(0.20)
    assert vols["equity_stressed"] == pytest.approx(0.40)
    assert vols["rate_stressed"] == pytest.approx(0.20)
    assert vols["calm"] == pytest.approx(0.10)
    assert regimes["equity_stressed"].window.rule == "full_sample"
    assert regimes["equity_stressed"].equity_volatility_multiplier == 2.0
    assert regimes["equity_stressed"].window_range == regimes["full"].window_range
    assert regimes["calm"].window.selecting_series == "swap_margin_outflow"
    x = inputs.changes.sort("date").select(*[f"d_{c}" for c in NODE_COLUMNS]).to_numpy()
    dates = inputs.changes.sort("date").get_column("date").to_list()
    for r in regimes.values():
        omega = np.asarray(r.omega)
        assert omega.shape == (9, 9)
        assert np.all(omega[:8, 8] == 0.0)
        start = dates.index(r.window.start)
        window = x[start : start + r.window.n_obs]
        assert np.allclose(omega[:8, :8], np.cov(window, rowvar=False), rtol=1e-12, atol=0.0)
        assert r.window_range.node_largest == window[:, 5].max()
    # Without an equity series nu is fitted to the repo-pool value change alone.
    repo = (-25.0 * 4.5 * x[:, 5] - 20.0 * 8.2 * x[:, 7])[:, None]
    tail = p.distribution.tail
    assert tail.estimated_on == ("repo_collateral",)
    assert tail.nu == pytest.approx(fit_student_t(repo, np.atleast_2d(np.var(repo, ddof=1))).nu)
    assert "univariate" in tail.basis
    assert p.distribution.rejected_alternative.estimated_on == NODE_COMPONENTS
    d = result.diagnostics
    assert d.test_series == ("swap_margin_outflow", "repo_collateral")
    assert len(d.paths) == 8 and all(r.equity is None for r in d.paths)
    assert all(r.paths_beyond_any == r.node.paths_beyond for r in d.paths)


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
    assert read_parameters(out_dir / "parameters.json").schema_version == 4
    diagnostics = read_diagnostics(out_dir / "diagnostics.json")
    assert diagnostics.monte_carlo[0].n_sums == MIN_MC_SUMS
    report = runner.invoke(app, ["report", "--out-dir", str(out_dir)])
    assert report.exit_code == 0
    assert "rule in force" in report.output
    assert "original coverage rule" in report.output
    assert "shared nu" in report.output and "rejected alternative" in report.output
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
