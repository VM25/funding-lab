"""Funding terms read from the lattice and regime files, and their daily schedule."""

import pytest
from sizing_testing import funding_lattice, funding_regimes, reference_config

from marginbound.config.schema import CostLevel, RegimeSet
from marginbound.sizing.funding import (
    NORMAL_POINT,
    funding_checks,
    named_point,
    normal_terms,
    regime_point,
    regime_scenario,
)
from marginbound.sizing.model import day_schedule
from marginbound.sizing.sensitivities import SizingError

REGIMES = ("normal", "tightened", "severe")


def test_sizing_presets_pass_the_funding_checks() -> None:
    funding_checks(funding_lattice(), funding_regimes(), reference_config())


@pytest.mark.parametrize("name", REGIMES)
@pytest.mark.parametrize("limit", [0.0, 5.0])
def test_sizing_regime_scenarios_equal_the_lattice_points(name: str, limit: float) -> None:
    """Each named regime of the regime file has the terms of the lattice point of the same
    name, at every standby level."""
    lattice, regimes = funding_lattice(), funding_regimes()
    point, terms = regime_point(regimes, lattice, name, limit)
    assert point.name == name and point.standby_limit == limit
    assert terms.same_terms(point.scenario(lattice))
    assert terms.name == name


def test_sizing_normal_terms_come_from_the_lattice() -> None:
    normal = normal_terms(funding_lattice())
    assert NORMAL_POINT == "normal"
    assert (
        normal.overnight_rollover,
        normal.uncommitted_availability,
        normal.repo_haircut,
        normal.term_renewal,
        normal.ia_multiplier,
        normal.liquidation_cost,
    ) == (1.0, 1.0, 0.05, True, 1.0, CostLevel.NORMAL)


def test_sizing_severe_schedule_by_day() -> None:
    """Severe, onset day 5: day 4 has the normal terms; on day 5 the rollover is 0.25, the
    availability 0 and the sale cost severe, while the haircut (7% lag 1) and the multiplier
    (notified day 5, effective day 6) are still normal; from day 6 the haircut is 10%, the
    multiplier 1.5 and the rollover 1 again."""
    terms = regime_scenario(funding_regimes(), funding_lattice(), "severe")
    day4, day5, day6 = (day_schedule(terms, day) for day in (4, 5, 6))
    assert (day4.rollover, day4.availability, day4.haircut, day4.ia_multiplier, day4.cost) == (
        1.0,
        1.0,
        0.05,
        1.0,
        CostLevel.NORMAL,
    )
    assert (day5.rollover, day5.availability, day5.haircut, day5.ia_multiplier, day5.cost) == (
        0.25,
        0.0,
        0.05,
        1.0,
        CostLevel.SEVERE,
    )
    assert (day6.rollover, day6.availability, day6.haircut, day6.ia_multiplier, day6.cost) == (
        1.0,
        0.0,
        0.1,
        1.5,
        CostLevel.SEVERE,
    )
    assert terms.liquidation_day == 5


def test_sizing_tightened_cost_applies_from_the_onset_day() -> None:
    lattice = funding_lattice()
    terms = named_point(lattice, "tightened", 5.0).scenario(lattice)
    assert day_schedule(terms, 4).cost is CostLevel.NORMAL
    assert day_schedule(terms, 5).cost is CostLevel.STRESSED
    assert day_schedule(terms, 30).cost is CostLevel.STRESSED


def _edited(regimes: RegimeSet, name: str, **changes: object) -> RegimeSet:
    edited = tuple(
        regime.model_copy(update=changes) if regime.name == name else regime
        for regime in regimes.regimes
    )
    return regimes.model_copy(update={"regimes": edited})


def test_sizing_disagreeing_files_are_rejected() -> None:
    """A regime whose haircut differs from the lattice point fails the checks, and its
    scenario is refused."""
    lattice = funding_lattice()
    regimes = _edited(funding_regimes(), "tightened", repo_haircut=0.1)
    with pytest.raises(SizingError, match=r"regime\.tightened\.repo_haircut"):
        funding_checks(lattice, regimes, reference_config())
    with pytest.raises(SizingError, match="differs from the lattice point"):
        regime_point(regimes, lattice, "tightened", 5.0)


def test_sizing_unknown_regime_is_rejected() -> None:
    with pytest.raises(SizingError, match="unknown funding regime"):
        regime_scenario(funding_regimes(), funding_lattice(), "complete_withdrawal")
