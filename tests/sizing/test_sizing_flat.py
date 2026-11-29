"""Flat-market outcomes over the funding lattice, reference configuration."""

import pytest
from sizing_testing import reference_config, regime_set, synthetic_parameters

from marginbound.config.schema import CostLevel
from marginbound.sizing.flat import LatticePoint, flat_lattice, lattice_points, regime_point
from marginbound.sizing.model import Policy
from marginbound.sizing.sensitivities import SizingError


def test_sizing_lattice_has_192_distinct_points() -> None:
    """4 rollover x 3 haircut x 2 availability x 2 renewal x 2 multiplier x 2 standby."""
    points = lattice_points()
    assert len(points) == 192
    assert len({point.label for point in points}) == 192


def test_sizing_named_regimes_are_lattice_points() -> None:
    regimes = regime_set()
    points = set(lattice_points())
    for regime in regimes.regimes:
        assert regime_point(regime, 5.0) in points
    assert regime_point(regimes.regime("severe"), 5.0).cost_level() is CostLevel.SEVERE


def test_sizing_flat_outcomes_of_the_named_regimes() -> None:
    """Normal and tightened survive under every policy; severe fails on day 10 with 9.00
    unmet under no sales and survives when the policy unwinds on the notices."""
    regimes = regime_set()
    points = tuple(regime_point(regime, 5.0) for regime in regimes.regimes)
    for policy in Policy:
        outcomes = flat_lattice(reference_config(), synthetic_parameters(), policy, points=points)
        by_regime = dict(zip([r.name for r in regimes.regimes], outcomes, strict=True))
        assert not by_regime["normal"].failed
        assert not by_regime["tightened"].failed
        severe = by_regime["severe"]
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


@pytest.mark.parametrize(("limit", "unmet"), [(5.0, 1.0), (0.0, 6.0)])
def test_sizing_complete_withdrawal_point(limit: float, unmet: float) -> None:
    point = LatticePoint(0.0, 0.05, 0.0, True, 1.0, limit)
    (outcome,) = flat_lattice(
        reference_config(), synthetic_parameters(), Policy.WATERFALL, points=(point,)
    )
    assert (outcome.day, outcome.deadline, outcome.obligation) == (
        5,
        "securities",
        "overnight_repo",
    )
    assert outcome.unmet == pytest.approx(unmet, abs=1e-12)


def test_sizing_unknown_haircut_has_no_cost_level() -> None:
    with pytest.raises(SizingError):
        LatticePoint(1.0, 0.06, 1.0, True, 1.0, 5.0).cost_level()
