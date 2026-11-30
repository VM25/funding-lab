"""The funding lattice of the study and its mapping onto funding conditions.

Every one of the 192 points (96 lender and market points at standby 0 and 5) is built as
funding conditions and read back; its behaviour on each day is checked against the
coordinate definitions with onset day 5: rollover on the onset day only (1 otherwise),
availability from the onset day, haircut from the day after, renewal of tranches noticed on
or after onset, the multiplier notified on onset and effective the next day, the
liquidation level of the haircut coordinate from the onset day itself, and the standby
limit from the as-of date. The named points equal the shipped regimes.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import dataclasses

import pytest
from stress_testing import lattice, reference_config, regimes

from marginbound.config.schema import CostLevel
from marginbound.funding.regimes import FundingConditions
from marginbound.stress.cells import (
    FUNDING_REGIMES,
    NAMED_LATTICE_POINTS,
    FundingRegimeRef,
    LatticePoint,
    lattice_points,
)
from marginbound.stress.lattice import (
    LATTICE_POINTS,
    NAMED_FUNDING_POINTS,
    FundingPoint,
    LatticeError,
    funding_conditions,
    funding_points,
    is_lattice_point,
    liquidation_level,
    named_funding_points,
    point_name,
    point_of_conditions,
    regime_point,
)

ONSET = 5
COST = {0.05: CostLevel.NORMAL, 0.07: CostLevel.STRESSED, 0.1: CostLevel.SEVERE}


def _conditions(point: FundingPoint) -> FundingConditions:
    return funding_conditions(
        point.point,
        reference_config(),
        lattice=lattice(),
        regimes=regimes(),
        standby_limit=point.standby_limit,
    )


def test_the_lattice_has_192_points() -> None:
    points = funding_points(lattice())
    assert len(points) == LATTICE_POINTS == lattice().levels.point_count == 192
    assert len({p.key for p in points}) == 192
    assert len(lattice_points(lattice())) == 96
    assert [(p.point.overnight_rollover, p.standby_limit) for p in points[:2]] == [
        (1.0, 0.0),
        (1.0, 5.0),
    ]
    named = named_funding_points(lattice())
    assert len(named) == NAMED_FUNDING_POINTS == 8
    assert [point_name(lattice(), p.point) for p in named[::2]] == list(NAMED_LATTICE_POINTS)


def test_every_point_round_trips_to_funding_conditions() -> None:
    config = reference_config()
    horizon = config.time.horizon_days
    dealers = [a.dealer_id for a in config.agreements]
    for point in funding_points(lattice()):
        conditions = _conditions(point)
        assert point_of_conditions(conditions, lattice()) == point
        coords = point.point
        assert conditions.standby_limit == point.standby_limit
        for day in range(1, horizon + 1):
            rollover = coords.overnight_rollover if day == ONSET else 1.0
            assert conditions.overnight_rollover_on(day) == rollover
            availability = coords.uncommitted_availability if day >= ONSET else 1.0
            assert conditions.uncommitted_availability_on(day) == availability
            haircut = coords.repo_haircut if day >= ONSET + 1 else config.repo.haircut
            assert conditions.repo_haircut_on(day) == haircut
            cost = COST[coords.repo_haircut] if day >= ONSET else CostLevel.NORMAL
            assert conditions.liquidation_cost_on(day) is cost
            renewed = coords.term_renewal if day >= ONSET else True
            assert conditions.term_renewed(day) is renewed
            for dealer in dealers:
                multiplier = coords.ia_multiplier if day >= ONSET + 1 else 1.0
                assert conditions.ia_multiplier_on(dealer, day) == multiplier
        notified = [n for n in conditions.notices(ONSET) if n.subject.endswith("multiplier")]
        assert len(notified) == (len(dealers) if coords.ia_multiplier != 1.0 else 0)
        for maturity in conditions.maturities:
            expected = coords.term_renewal if maturity.notice_day >= ONSET else True
            assert maturity.renewed is expected


def test_named_points_equal_the_shipped_regimes() -> None:
    config = reference_config()
    for name in FUNDING_REGIMES:
        point = regime_point(lattice(), regimes(), name)
        assert point == LatticePoint.named(lattice(), name)
        for standby in (0.0, 5.0):
            from_regime = funding_conditions(
                FundingRegimeRef(name),
                config,
                lattice=lattice(),
                regimes=regimes(),
                standby_limit=standby,
            )
            from_point = _conditions(FundingPoint(point, standby))
            assert from_point.name == name
            assert dataclasses.replace(from_regime, name=name) == from_point
            assert point_of_conditions(from_regime, lattice()) == FundingPoint(point, standby)
    withdrawal = LatticePoint.named(lattice(), "complete_withdrawal")
    assert (withdrawal.overnight_rollover, withdrawal.uncommitted_availability) == (0.0, 0.0)
    assert point_name(lattice(), withdrawal) == "complete_withdrawal"
    with pytest.raises(LatticeError):
        regime_point(lattice(), regimes(), "complete_withdrawal")


def test_liquidation_follows_the_haircut_coordinate() -> None:
    for point in lattice_points(lattice()):
        assert liquidation_level(lattice(), point) is COST[point.repo_haircut]


def test_points_off_the_lattice_are_refused() -> None:
    config = reference_config()
    off = LatticePoint(0.3, 0.05, 1.0, True, 1.0)
    assert not is_lattice_point(lattice(), off)
    assert point_name(lattice(), off) is None
    with pytest.raises(LatticeError):
        funding_conditions(off, config, lattice=lattice(), regimes=regimes(), standby_limit=5.0)
    with pytest.raises(LatticeError):
        point_of_conditions(FundingConditions.normal_conditions(config), lattice())
    shifted = dataclasses.replace(_conditions(named_funding_points(lattice())[0]), onset_day=6)
    with pytest.raises(LatticeError):
        point_of_conditions(shifted, lattice())
    standby = dataclasses.replace(
        _conditions(named_funding_points(lattice())[0]), standby_limit=10.0
    )
    with pytest.raises(LatticeError):
        point_of_conditions(standby, lattice())
    with pytest.raises(LatticeError):
        FundingPoint(LatticePoint.named(lattice(), "normal"), -1.0)


def test_renewal_notice_reaches_the_conditions() -> None:
    config = reference_config()
    point = LatticePoint.named(lattice(), "severe")
    for notice in (0, 1, 2):
        conditions = funding_conditions(
            point,
            config,
            lattice=lattice(),
            regimes=regimes(),
            standby_limit=5.0,
            renewal_notice_days=notice,
        )
        assert conditions.renewal_notice_days == notice
        first = conditions.maturities[0]
        assert (first.maturity_day, first.notice_day) == (10, 10 - notice)
        assert not first.renewed
