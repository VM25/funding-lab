"""Flat-market outcomes over the funding lattice, reference configuration."""

import pytest
from sizing_testing import funding_lattice, reference_config, synthetic_parameters

from marginbound.config.schema import CostLevel
from marginbound.sizing.flat import flat_lattice
from marginbound.sizing.funding import LatticePoint, lattice_points, named_point, point_by_label
from marginbound.sizing.model import Policy
from marginbound.sizing.sensitivities import SizingError

NAMED = ("normal", "tightened", "severe", "complete_withdrawal")


def test_sizing_lattice_has_192_distinct_points() -> None:
    """4 rollover x 3 haircut x 2 availability x 2 renewal x 2 multiplier x 2 standby."""
    points = lattice_points(funding_lattice())
    assert len(points) == 192
    assert len({point.label for point in points}) == 192
    assert sum(1 for point in points if point.name) == 8


def test_sizing_named_points_are_lattice_points() -> None:
    lattice = funding_lattice()
    points = set(lattice_points(lattice))
    for name in NAMED:
        point = named_point(lattice, name, 5.0)
        assert point in points
        assert point_by_label(lattice, point.label).name == name
    severe = named_point(lattice, "severe", 5.0).scenario(lattice)
    assert severe.liquidation_cost is CostLevel.SEVERE
    assert (severe.onset_day, severe.haircut_lag_days, severe.ia_effective_day) == (5, 1, 6)
    tightened = named_point(lattice, "tightened", 0.0).scenario(lattice)
    assert tightened.liquidation_cost is CostLevel.STRESSED
    with pytest.raises(SizingError):
        named_point(lattice, "severe", 2.5)
    with pytest.raises(SizingError):
        named_point(lattice, "unknown", 5.0)


def test_sizing_cost_follows_the_haircut_coordinate() -> None:
    """A point off the named points takes its liquidation cost from its haircut."""
    lattice = funding_lattice()
    point = point_by_label(lattice, "rho1-h10-k1-renew-m1-s5")
    assert point.name == ""
    assert point.scenario(lattice).liquidation_cost is CostLevel.SEVERE
    assert point_by_label(lattice, "rho1-h7-k1-renew-m1-s0").scenario(lattice).liquidation_cost is (
        CostLevel.STRESSED
    )


def test_sizing_flat_outcomes_of_the_named_points() -> None:
    """Normal and tightened survive under every policy; severe fails on day 10 with 9.00
    unmet under no sales and survives under every selling policy; complete withdrawal fails
    on day 5 under every policy with 1.00 unmet."""
    lattice = funding_lattice()
    points = tuple(named_point(lattice, name, 5.0) for name in NAMED)
    for policy in Policy:
        outcomes = flat_lattice(
            reference_config(), synthetic_parameters(), lattice, policy, points=points
        )
        by_name = dict(zip(NAMED, outcomes, strict=True))
        assert not by_name["normal"].failed
        assert not by_name["tightened"].failed
        severe = by_name["severe"]
        if policy is Policy.NO_SALES:
            assert (severe.day, severe.deadline, severe.obligation, severe.detail) == (
                10,
                "securities",
                "term_repo",
                "term_1",
            )
            assert severe.unmet == pytest.approx(9.0, abs=1e-12)
        else:
            assert not severe.failed
        withdrawal = by_name["complete_withdrawal"]
        assert (withdrawal.day, withdrawal.obligation) == (5, "overnight_repo")
        assert withdrawal.unmet == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(("limit", "unmet"), [(5.0, 1.0), (0.0, 6.0)])
def test_sizing_complete_withdrawal_point(limit: float, unmet: float) -> None:
    """Rollover 0 on day 5 with no availability: 16.00 against 10.00 of cash and the
    standby: 1.00 unmet with standby 5, 6.00 with standby 0."""
    lattice = funding_lattice()
    point = named_point(lattice, "complete_withdrawal", limit)
    (outcome,) = flat_lattice(
        reference_config(), synthetic_parameters(), lattice, Policy.WATERFALL, points=(point,)
    )
    assert (outcome.day, outcome.deadline, outcome.obligation) == (
        5,
        "securities",
        "overnight_repo",
    )
    assert outcome.unmet == pytest.approx(unmet, abs=1e-12)


@pytest.mark.parametrize("policy", list(Policy))
def test_sizing_withdrawal_with_availability_survives(policy: Policy) -> None:
    """Rollover 0 on day 5 with availability 1: the cap headroom of 20 covers the 16."""
    lattice = funding_lattice()
    point = point_by_label(lattice, "rho0-h5-k1-renew-m1-s5")
    (outcome,) = flat_lattice(
        reference_config(), synthetic_parameters(), lattice, policy, points=(point,)
    )
    assert not outcome.failed


def test_sizing_unknown_haircut_has_no_cost_level() -> None:
    with pytest.raises(SizingError):
        LatticePoint(1.0, 0.06, 1.0, True, 1.0, 5.0).scenario(funding_lattice())
    with pytest.raises(SizingError):
        point_by_label(funding_lattice(), "rho1-h6-k1-renew-m1-s5")
