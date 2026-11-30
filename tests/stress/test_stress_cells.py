"""Cells, keys, hashes, designs and path-identifier reservations."""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stress_testing import ROOT, flat_cell, lattice, regimes, stochastic_cell

from marginbound.counterparty import types as counterparty_types
from marginbound.market.streams import PILOT, PRODUCTION, PathBlock
from marginbound.simulation import standard
from marginbound.stress.cells import (
    CONFIGURATION_FAMILY,
    CONSTRUCTIBLE_CONFIGURATIONS,
    DEALERS,
    NAMED_LATTICE_POINTS,
    POLICY_NAMES,
    REFERENCE_TERMS,
    REVERSE_DIRECTIONS,
    REVERSE_VERIFICATION,
    ROLE_CAPACITY,
    Cell,
    CellError,
    ContractTerm,
    Contrast,
    DefaultDesign,
    DefaultMode,
    Factor,
    FundingRegimeRef,
    LatticePoint,
    MarketShock,
    PathRole,
    ReverseTarget,
    Sensitivity,
    SensitivityName,
    TermVariant,
    lattice_points,
    named_lattice_points,
    reverse_generator,
    role_of,
    role_path_ids,
)

REFERENCE_KEY = (
    "cell/1|cfg=lev14-cash10|fund=regime:severe|standby=5.0|policy=waterfall"
    "|cov=equity_stressed|law=student_t|shock=none|terms=reference|default=none"
    "|sens=reference"
)


def _examples() -> list[Cell]:
    point = LatticePoint(0.25, 0.1, 0.0, False, 1.5)
    forced = DefaultDesign(DefaultMode.FORCED, "dealer_a", "medium", 1.0, move=-0.05)
    return [
        stochastic_cell(),
        flat_cell("rolling_horizon", "tightened", 0.0),
        Cell("lev44-cash10", point, 0.0, "buffer", shock=MarketShock((0.5, -1.25, 0.0, 0.3), 5)),
        stochastic_cell("buffer").but(default=forced),
        stochastic_cell("buffer").but(default=forced.paired()),
        stochastic_cell().but(
            default=DefaultDesign(
                DefaultMode.UNCONDITIONAL, None, "high", -2.0, margin_period=1, recovery_rate=0.15
            )
        ),
        stochastic_cell().but(terms=TermVariant(ContractTerm.REPO_TENOR, "all_overnight")),
        stochastic_cell("rolling_horizon").but(
            sensitivity=Sensitivity(SensitivityName.FORECAST_QUANTILE, "0.99")
        ),
        stochastic_cell().but(default=forced, law="gaussian", covariance="calm"),
    ]


def test_reference_key_is_stable() -> None:
    cell = stochastic_cell()
    assert cell.key == REFERENCE_KEY
    assert cell.hash == hashlib.sha256(REFERENCE_KEY.encode("utf-8")).hexdigest()
    assert cell.short_hash == cell.hash[:16]


@pytest.mark.parametrize("cell", _examples(), ids=lambda c: c.short_hash)
def test_key_round_trips(cell: Cell) -> None:
    parsed = Cell.from_key(cell.key)
    assert parsed == cell
    assert parsed.key == cell.key
    assert parsed.hash == cell.hash


def test_keys_are_distinct_across_examples() -> None:
    keys = [cell.key for cell in _examples()]
    assert len(set(keys)) == len(keys)


def test_numbers_are_canonical() -> None:
    assert stochastic_cell(standby_limit=5).key == stochastic_cell(standby_limit=5.0).key
    shock = MarketShock((-0.0, 0.0, 0.0, 0.1), 1)
    assert shock.key == "0.0,0.0,0.0,0.1/r1/o5"
    with pytest.raises(CellError):
        Cell.from_key(REFERENCE_KEY.replace("standby=5.0", "standby=5.00"))
    with pytest.raises(CellError):
        Cell.from_key(REFERENCE_KEY.replace("cell/1", "cell/2"))


@pytest.mark.parametrize(
    "build",
    [
        lambda: stochastic_cell().but(funding=LatticePoint(1.0, 0.05, 1.0, True, 1.0)),
        lambda: flat_cell().but(covariance="full"),
        lambda: stochastic_cell().but(covariance=None),
        lambda: stochastic_cell(configuration="lev64-cash20"),
        lambda: stochastic_cell(policy="hold"),
        lambda: stochastic_cell(standby_limit=-1.0),
        lambda: stochastic_cell().but(
            sensitivity=Sensitivity(SensitivityName.FORECAST_QUANTILE, "0.5")
        ),
        lambda: flat_cell().but(
            sensitivity=Sensitivity(SensitivityName.FORECAST_COVARIANCE, "scenario")
        ),
        lambda: flat_cell().but(default=DefaultDesign(DefaultMode.FORCED, "dealer_a", "low", 0.0)),
        lambda: MarketShock((0.0, 0.0, 0.0, 0.0), 5),
        lambda: MarketShock((0.0, 0.0, 0.0, 0.1), 3),
        lambda: DefaultDesign(DefaultMode.NONE, beta=0.0),
        lambda: DefaultDesign(DefaultMode.FORCED, "dealer_c", "low", 0.0),
        lambda: DefaultDesign(DefaultMode.FORCED, "dealer_a", "low", 0.7),
        lambda: DefaultDesign(DefaultMode.FORCED, "dealer_a", "low", 0.0, margin_period=10),
        lambda: DefaultDesign(DefaultMode.FORCED, "dealer_a", "low", 0.0, calibration_set=10),
        lambda: TermVariant(ContractTerm.REPO_TENOR, "ladder"),
        lambda: Sensitivity(SensitivityName.EQUITY_PREMIUM, "0.0"),
        lambda: FundingRegimeRef("complete_withdrawal"),
        lambda: stochastic_cell().but(
            default=DefaultDesign(DefaultMode.FORCED, "dealer_a", "low", 0.0),
            sensitivity=Sensitivity(SensitivityName.EQUITY_PREMIUM, "0.05"),
        ),
    ],
    ids=[f"case{k}" for k in range(20)],
)
def test_invalid_definitions_are_refused(build: Callable[[], object]) -> None:
    with pytest.raises(CellError):
        build()


def test_constants_agree_with_the_engine_and_counterparty_stage() -> None:
    assert POLICY_NAMES == standard.POLICY_NAMES
    assert DEALERS == counterparty_types.DEALERS
    assert counterparty_types.BETA_GRID == (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
    assert tuple(p.name for p in counterparty_types.INTENSITY_PRESETS) == ("low", "medium", "high")
    assert counterparty_types.COVARIANCE_REGIMES == ("full", "equity_stressed", "rate_stressed")
    for name in CONSTRUCTIBLE_CONFIGURATIONS:
        assert (ROOT / "config" / "grid" / f"{name}.json").is_file()
    assert len(CONSTRUCTIBLE_CONFIGURATIONS) == 11
    assert set(CONFIGURATION_FAMILY) <= set(CONSTRUCTIBLE_CONFIGURATIONS)


def test_named_lattice_points_match_the_funding_regimes() -> None:
    points = dict(zip(NAMED_LATTICE_POINTS, named_lattice_points(lattice()), strict=True))
    for regime in regimes().regimes:
        point = points[regime.name]
        assert point.overnight_rollover == regime.overnight_rollover_onset
        assert point.repo_haircut == regime.repo_haircut
        assert point.uncommitted_availability == regime.uncommitted_availability
        assert point.term_renewal == regime.term_renewal
        assert point.ia_multiplier == regime.ia_multiplier
    assert len(lattice_points(lattice())) == 96
    assert len(set(lattice_points(lattice()))) == 96


def test_path_roles_are_disjoint_and_identified() -> None:
    pilot = role_path_ids(PathRole.PILOT, 0, 50)
    final = role_path_ids(PathRole.FINAL, 0, 50)
    convergence = role_path_ids(PathRole.CONVERGENCE, 0, 50)
    assert np.array_equal(final, PathBlock(PRODUCTION, 0, 50).path_ids)
    assert np.array_equal(pilot, PathBlock(PILOT, 0, 50).path_ids)
    assert np.array_equal(convergence, PathBlock(PRODUCTION, ROLE_CAPACITY, 50).path_ids)
    assert not set(pilot) & set(final)
    assert not set(final) & set(convergence)
    pairs = ((PathRole.PILOT, pilot), (PathRole.FINAL, final), (PathRole.CONVERGENCE, convergence))
    for role, ids in pairs:
        assert role_of(int(ids[7])) == (role, 7)
    last_final = role_path_ids(PathRole.FINAL, ROLE_CAPACITY - 1, 1)
    assert role_of(int(last_final[0])) == (PathRole.FINAL, ROLE_CAPACITY - 1)
    with pytest.raises(CellError):
        role_path_ids(PathRole.FINAL, ROLE_CAPACITY - 1, 2)
    with pytest.raises(CellError):
        role_of(-1)


def test_reverse_draws_are_keyed_and_reproducible() -> None:
    first = reverse_generator(REVERSE_DIRECTIONS, "all", 0).random(8)
    again = reverse_generator(REVERSE_DIRECTIONS, "all", 0).random(8)
    assert np.array_equal(first, again)
    other_round = reverse_generator(REVERSE_VERIFICATION, "abc123", 1).random(8)
    round_zero = reverse_generator(REVERSE_VERIFICATION, "abc123", 0).random(8)
    other_label = reverse_generator(REVERSE_VERIFICATION, "abc124", 0).random(8)
    assert not np.array_equal(other_round, round_zero)
    assert not np.array_equal(other_label, round_zero)
    with pytest.raises(CellError):
        reverse_generator("market", "all", 0)
    with pytest.raises(CellError):
        reverse_generator(REVERSE_VERIFICATION, "Has Space", 0)


def test_contrast_requires_one_factor() -> None:
    base = stochastic_cell()
    with pytest.raises(CellError):
        Contrast(Factor.POLICY, base, base.but(policy="buffer", law="gaussian"))
    with pytest.raises(CellError):
        Contrast(Factor.POLICY, base, base)
    assert Contrast(Factor.POLICY, base, base.but(policy="buffer")).key.startswith("contrast/1|")


def test_reverse_target_key() -> None:
    point = LatticePoint.named(lattice(), "severe")
    target = ReverseTarget("lev14-cash10", point, 0.0, "buffer", 5)
    assert target.key == (
        "reverse/1|cfg=lev14-cash10|fund=lattice:rho=0.25:h=0.1:k=0.0:renew=0:m=1.5"
        "|standby=0.0|policy=buffer|ramp=5|terms=reference|sens=reference"
    )
    assert target.terms == REFERENCE_TERMS
    with pytest.raises(CellError):
        ReverseTarget("lev14-cash10", point, 0.0, "buffer", 2)
