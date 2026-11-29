from pathlib import Path

import pytest
from config_testing import CONFIG_DIR, GRID_DIR, reference_config, scaled

from marginbound.config.grid import (
    GridError,
    GridPoint,
    GridRules,
    build_grid,
    build_point,
    ceil_to,
    grid_rows,
    point_label,
    write_grid,
)
from marginbound.config.opening import Status, opening_report
from marginbound.config.schema import (
    FundConfig,
    Location,
    OvernightIndexSwap,
    fund_config_json,
    load_fund_config,
)


@pytest.fixture
def reference() -> FundConfig:
    return reference_config()


@pytest.fixture(scope="module")
def grid() -> tuple[GridPoint, ...]:
    return build_grid(reference_config())


def _point(grid: tuple[GridPoint, ...], label: str) -> GridPoint:
    return next(point for point in grid if point.label == label)


def _inventory(config: FundConfig) -> dict[tuple[str, str, str | None], float]:
    return {
        (entry.line_id, entry.location.value, entry.dealer_id): entry.market_value
        for entry in config.inventory
    }


def test_labels_cover_the_grid(grid: tuple[GridPoint, ...]) -> None:
    assert [point.label for point in grid] == [
        f"lev{lev}-cash{cash}" for lev in (14, 24, 44, 64) for cash in (5, 10, 20)
    ]
    assert point_label(2.4, 10.0) == "lev24-cash10"


def test_ceil_to_ignores_binary_noise() -> None:
    assert ceil_to(45.000000000000007, 0.01) == 45.0
    assert ceil_to(3.7469387755102, 0.05) == 3.75
    assert ceil_to(2.1857142857142, 0.05) == 2.2
    assert ceil_to(150.26315789473685, 0.01) == 150.27
    with pytest.raises(ValueError):
        ceil_to(1.0, 0.0)


def test_lev24_cash10_by_hand(grid: tuple[GridPoint, ...]) -> None:
    """Hand-worked figures for 2.4x leverage with free cash 10 (USD millions).

    Total assets 2.4 x 100 = 240; added Treasuries 240 - 140 = 100, split 30:40:20 so the
    lines scale by 1 + 100/90: T2 63.3333, T5 84.4444, T10 42.2222 (total 190).
    Repo: overnight 16; added 100 split equally, term 1 and term 2 each 12 + 50 = 62;
    principal 140; lender cap 140 + 20 = 160.
    Added swaps 0.97 x 100 = 97, 48.5 per dealer; total swap notional 60 + 97 = 157.
    Independent amount at 2% on 5-year swaps: Dealer A 3.00 + 0.60 + 0.97 = 4.57, Dealer B
    1.50 + 0.60 + 0.97 = 3.07. Posted in T2 at 98%: 4.57 x 1.02 / 0.98 = 4.7565 -> 4.80
    (valued 4.704), 3.07 x 1.02 / 0.98 = 3.1953 -> 3.20 (valued 3.136).
    Repo pool: 140 / 0.95 + (45 - 40 / 0.95) = 147.3684 + 2.8947 = 150.2632 -> 150.27,
    filled from T10 42.2222, T5 84.4444 and T2 23.6033; coverage 150.27 x 0.95 = 142.7565.
    Unencumbered: T2 63.3333 - 23.6033 - 4.80 - 3.20 = 31.73; T5 0; T10 0.
    Hedge: Treasuries (63.3333 x 1.9 + 84.4444 x 4.5 + 42.2222 x 8.2) x 1e-4 = 0.0846556,
    swaps 157 x 4.6e-4 = 0.07222, ratio 0.853104.
    """
    point = _point(grid, "lev24-cash10")
    assert point.constructible
    config, report = point.config, point.report
    assert config is not None and report is not None
    assert report.feasible

    lines = {line.line_id: line.opening_market_value for line in config.treasuries}
    assert lines == pytest.approx({"T2": 190 / 3, "T5": 760 / 9, "T10": 380 / 9}, abs=1e-12)
    assert sum(lines.values()) == pytest.approx(190.0, abs=1e-12)
    tranches = {tranche.tranche_id: tranche.principal for tranche in config.repo.tranches}
    assert tranches == {"overnight": 16.0, "term_1": 62.0, "term_2": 62.0}
    assert report.uncommitted_cap == pytest.approx(160.0, abs=1e-12)
    added = {
        trade.trade_id: trade.notional
        for trade in config.trades
        if isinstance(trade, OvernightIndexSwap) and trade.trade_id.endswith("-ADD")
    }
    assert added == {"A-OIS-ADD": 48.5, "B-OIS-ADD": 48.5}

    positions = {position.dealer_id: position for position in report.independent_amounts}
    assert positions["dealer_a"].requirement == pytest.approx(4.57, abs=1e-12)
    assert positions["dealer_b"].requirement == pytest.approx(3.07, abs=1e-12)
    assert positions["dealer_a"].posted_securities == pytest.approx(4.80, abs=1e-12)
    assert positions["dealer_b"].posted_securities == pytest.approx(3.20, abs=1e-12)
    assert positions["dealer_a"].valued == pytest.approx(4.704, abs=1e-12)
    assert positions["dealer_b"].valued == pytest.approx(3.136, abs=1e-12)

    inventory = _inventory(config)
    assert inventory[("T10", "repo_pool", None)] == pytest.approx(380 / 9, abs=1e-12)
    assert inventory[("T5", "repo_pool", None)] == pytest.approx(760 / 9, abs=1e-12)
    assert inventory[("T2", "repo_pool", None)] == pytest.approx(150.27 - 380 / 9 - 760 / 9)
    assert report.repo_pool == pytest.approx(150.27, abs=1e-9)
    assert report.check("repo.coverage").provided == pytest.approx(142.7565, abs=1e-9)
    assert dict(report.unencumbered_by_line) == pytest.approx(
        {"T2": 31.73, "T5": 0.0, "T10": 0.0}, abs=1e-9
    )
    assert report.unencumbered_treasuries == pytest.approx(31.73, abs=1e-9)

    sheet = report.balance_sheet
    assert (sheet.total_assets, sheet.nav) == pytest.approx((240.0, 100.0), abs=1e-9)
    assert sheet.leverage == pytest.approx(2.4, abs=1e-12)
    assert report.hedge.swap_notional == pytest.approx(157.0, abs=1e-12)
    assert report.hedge.hedge_ratio == pytest.approx(0.07222 / 0.08465555555555556, abs=1e-12)


def test_lev14_cash10_is_the_reference(grid: tuple[GridPoint, ...], reference: FundConfig) -> None:
    """The reference point keeps the reference encumbrance: Dealer B stays at the 2.25
    posted, where the posting rule alone would give 2.10 x 1.02 / 0.98 = 2.1857 -> 2.20."""
    point = _point(grid, "lev14-cash10")
    assert point.constructible and point.config is not None
    expected = reference.model_dump(mode="json")
    expected["name"] = "lev14-cash10"
    assert point.config.model_dump(mode="json") == expected
    assert fund_config_json(point.config) == fund_config_json(reference).replace(
        '"name": "reference"', '"name": "lev14-cash10"'
    )
    assert _inventory(point.config)[("T2", "custodian", "dealer_b")] == 2.25


def test_lev14_cash_variants_move_only_free_t2(
    grid: tuple[GridPoint, ...], reference: FundConfig
) -> None:
    """Free cash 5 and 20 move unencumbered T2 by +5 and -10: 29.00 and 14.00 free."""
    for label, cash, free_t2 in (("lev14-cash5", 5.0, 29.0), ("lev14-cash20", 20.0, 14.0)):
        point = _point(grid, label)
        assert point.constructible and point.config is not None
        inventory = _inventory(point.config)
        differences = {
            key: value for key, value in inventory.items() if _inventory(reference)[key] != value
        }
        assert differences == pytest.approx({("T2", "free", None): free_t2}, abs=1e-12)
        assert point.config.opening_cash == cash
        lines = {line.line_id: line.opening_market_value for line in point.config.treasuries}
        assert lines == pytest.approx({"T2": 40.0 - cash, "T5": 40.0, "T10": 20.0}, abs=1e-12)


def test_rules_reproduce_the_reference_pool_by_the_exact_excess(
    grid: tuple[GridPoint, ...],
) -> None:
    """The pool rule adds the exact reference excess 45 - 40 / 0.95 = 2.894737; with the
    rounded 2.895 the reference pool would be 42.105263 + 2.895 = 45.000263 -> 45.01. At
    2.4x, 4.4x and 6.4x both readings round to 150.27, 360.79 and 571.32."""
    assert ceil_to(40 / 0.95 + (45 - 40 / 0.95), 0.01) == 45.0
    assert ceil_to(40 / 0.95 + 2.895, 0.01) == 45.01
    pools = {row.label: row.repo_pool for row in grid_rows(grid) if row.label.endswith("cash10")}
    assert pools == pytest.approx(
        {
            "lev14-cash10": 45.0,
            "lev24-cash10": 150.27,
            "lev44-cash10": 360.79,
            "lev64-cash10": 571.32,
        },
        abs=1e-9,
    )
    for principal, pool in ((140.0, 150.27), (340.0, 360.79), (540.0, 571.32)):
        assert ceil_to(principal / 0.95 + 2.895, 0.01) == pool


def test_pool_rule_is_on_principal_not_accrued_interest(reference: FundConfig) -> None:
    """Opening accrued interest of 0.5 is a liability, so NAV is 99.50 and the reference
    leverage 140 / 99.5 = 1.4070. At 2.4x total assets are 2.4 x 99.5 = 238.80, so 98.80 of
    repo principal is added (138.80 in all), and the pool is principal / 0.95 plus
    45 - 40 / 0.95, whatever interest has accrued: 146.1053 + 2.8947 = 149.00 (counting the
    0.5 would give 149.53). At the reference leverage nothing is added and the reference
    encumbrance is kept unchanged; 1.4x would need total assets of 139.30, below the
    reference 140.00, and is reported as not constructible."""
    data = reference.model_dump(mode="json")
    data["repo"]["tranches"][1]["opening_accrued_interest"] = 0.5
    accrued = FundConfig.model_validate(data)
    lev24 = build_point(accrued, 2.4, 10.0)
    assert lev24.constructible and lev24.report is not None
    assert lev24.report.balance_sheet.nav == pytest.approx(99.5, abs=1e-9)
    assert lev24.report.balance_sheet.leverage == pytest.approx(2.4, abs=1e-9)
    assert lev24.report.repo_pool == pytest.approx(149.0, abs=1e-9)
    assert ceil_to(138.8 / 0.95 + 45.0 - 40.0 / 0.95, 0.01) == 149.0
    own = build_point(accrued, 140.0 / 99.5, 10.0)
    assert own.config is not None
    assert _inventory(own.config) == _inventory(accrued)
    lev14 = build_point(accrued, 1.4, 10.0)
    assert not lev14.constructible
    assert lev14.reason == (
        "target total assets 139.300000 are below the reference total assets 140.000000"
    )


def test_point_not_constructible_is_reported_not_fixed(grid: tuple[GridPoint, ...]) -> None:
    """6.4x with cash 20: unencumbered T2 at cash 10 is 196.6667 - 177.9867 - 8.80 - 7.25
    = 2.63, short of the 10 moved into cash."""
    point = _point(grid, "lev64-cash20")
    assert not point.constructible
    assert point.config is None
    assert "needs 10.000000 of unencumbered T2 but only 2.630000 remains" in point.reason
    assert [p.label for p in grid if not p.constructible] == ["lev64-cash20"]


def test_infeasible_point_is_not_constructible(reference: FundConfig) -> None:
    """With an insolvency threshold of 100 the NAV test (NAV strictly above it) fails at
    every point; the builder records the failing test and changes nothing."""
    data = reference.model_dump(mode="json")
    data["failure"]["insolvency_nav_threshold"] = 100.0
    point = build_point(FundConfig.model_validate(data), 2.4, 10.0)
    assert not point.constructible
    assert point.reason == "opening report infeasible: balance_sheet.nav deficit 0.000000"
    assert point.report is not None and not point.report.feasible
    assert point.report.balance_sheet.nav == pytest.approx(100.0, abs=1e-9)


def test_every_constructible_point_is_feasible_and_conserves_nav(
    grid: tuple[GridPoint, ...],
) -> None:
    for point in grid:
        if not point.constructible:
            continue
        assert point.report is not None and point.report.feasible
        sheet = point.report.balance_sheet
        assert sheet.nav == pytest.approx(100.0, abs=1e-9)
        assert sheet.leverage == pytest.approx(point.leverage, abs=1e-9)
        assert sheet.cash == point.cash
        assert sheet.equity == 40.0
        assert all(check.status is Status.PASS for check in point.report.checks)


def test_grid_rows(grid: tuple[GridPoint, ...]) -> None:
    rows = {row.label: row for row in grid_rows(grid)}
    assert len(rows) == 12
    assert rows["lev64-cash20"].reason
    assert not rows["lev64-cash20"].feasible
    lev64 = rows["lev64-cash10"]
    assert lev64.repo_principal == pytest.approx(540.0, abs=1e-9)
    assert lev64.uncommitted_cap == pytest.approx(560.0, abs=1e-9)
    assert lev64.repo_pool == pytest.approx(571.32, abs=1e-9)
    assert lev64.swap_notional == pytest.approx(545.0, abs=1e-9)
    assert lev64.unencumbered_treasuries == pytest.approx(2.63, abs=1e-9)
    assert [p.posted_securities for p in lev64.independent_amounts] == pytest.approx([8.8, 7.25])


def test_committed_grid_files_match_a_fresh_build(
    grid: tuple[GridPoint, ...], tmp_path: Path
) -> None:
    written = write_grid(grid, tmp_path)
    assert sorted(path.name for path in written) == sorted(
        path.name for path in GRID_DIR.glob("*.json")
    )
    for path in written:
        assert (GRID_DIR / path.name).read_text(encoding="utf-8") == path.read_text(
            encoding="utf-8"
        )
        config = load_fund_config(path)
        assert config.name == path.stem
        assert path.read_text(encoding="utf-8") == fund_config_json(config)


@pytest.mark.parametrize("factor", [0.5, 2.0, 10.0])
def test_scaled_reference_builds_a_scaled_grid(factor: float) -> None:
    """Scaling every amount of the reference, the cash targets and the rounding increments
    by a common factor scales every grid figure and preserves constructibility."""
    reference = load_fund_config(CONFIG_DIR / "reference.json")
    rules = GridRules(
        cash_levels=tuple(factor * cash for cash in GridRules().cash_levels),
        ia_posting_increment=factor * 0.05,
        pool_increment=factor * 0.01,
    )
    base_rows = grid_rows(build_grid(reference))
    scaled_rows = grid_rows(build_grid(scaled(reference, factor), rules))
    for base, scaled_row in zip(base_rows, scaled_rows, strict=True):
        assert scaled_row.constructible == base.constructible
        assert scaled_row.unencumbered_treasuries == pytest.approx(
            factor * base.unencumbered_treasuries, rel=1e-9, abs=1e-9
        )
        assert scaled_row.repo_pool == pytest.approx(factor * base.repo_pool, rel=1e-9)
        assert scaled_row.uncommitted_cap == pytest.approx(factor * base.uncommitted_cap)
        assert [p.posted_securities for p in scaled_row.independent_amounts] == pytest.approx(
            [factor * p.posted_securities for p in base.independent_amounts], rel=1e-9
        )
        if base.hedge_ratio is None:
            assert scaled_row.hedge_ratio is None
        else:
            assert scaled_row.hedge_ratio == pytest.approx(base.hedge_ratio, rel=1e-9)


def test_unsupported_reference_is_rejected(reference: FundConfig) -> None:
    with pytest.raises(GridError, match="T30"):
        build_point(reference, 2.4, 10.0, GridRules(pool_fill_order=("T10", "T5", "T30")))
    data = reference.model_dump(mode="json")
    data["opening_cash"] = 9.0
    data["cash_independent_amounts"] = [{"dealer_id": "dealer_a", "amount": 1.0}]
    with pytest.raises(GridError, match="securities only"):
        build_point(FundConfig.model_validate(data), 2.4, 10.0)


def test_build_leaves_reference_unchanged(reference: FundConfig) -> None:
    before = reference.model_dump()
    build_grid(reference)
    assert reference.model_dump() == before
    assert opening_report(reference).feasible
    assert all(entry.location is not Location.STANDBY_POOL for entry in reference.inventory)
