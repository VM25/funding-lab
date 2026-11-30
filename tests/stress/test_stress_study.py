"""The study plan: every group, count, cell, stratum and direction set of the design, the
order of execution, the probe order of the searches and the reduced plans of trials."""

from __future__ import annotations

import sys
from collections import Counter
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import pytest
from stress_testing import ROOT, lattice

from marginbound.stress.cells import (
    CONFIGURATION_FAMILY,
    OPTIMISED_POLICY,
    REFERENCE_CONFIGURATION,
    DefaultMode,
    Factor,
    FundingRegimeRef,
    MarketShock,
    named_lattice_points,
)
from marginbound.stress.design import (
    HEADLINE,
    HEADLINE_CELLS,
    HEADLINE_QUANTITIES,
    RESILIENCE_POINTS,
    resilience_blocks,
)
from marginbound.stress.execution import load_plan
from marginbound.stress.reproduction import draw_sample
from marginbound.stress.runner import PlanSpec
from marginbound.stress.sampling import PathPlan
from marginbound.stress.study import (
    DESIGN_SCALE,
    GROUP_ORDER,
    GroupCount,
    StudyError,
    StudyPlan,
    StudyScale,
    trial_scale,
)
from marginbound.stress.targeted import EscalationPlan, RandomPlan, TargetedPlan


@cache
def plan() -> StudyPlan:
    return load_plan(ROOT, DESIGN_SCALE)


def counts() -> dict[str, GroupCount]:
    return {c.letter: c for c in plan().counts()}


def _path_count(spec: PlanSpec) -> int:
    assert isinstance(spec, PathPlan)
    return spec.path_count


def test_groups_in_order_of_execution_and_headline_declared_once() -> None:
    assert tuple(g.letter for g in plan().groups) == GROUP_ORDER
    assert GROUP_ORDER[:3] == ("A", "C", "B")
    assert [label for label, _ in HEADLINE_CELLS] == ["H1", "H2", "H3", "H4"]
    assert HEADLINE["H3"].configuration == "lev64-cash10"
    assert HEADLINE["H4"].covariance == "full"
    assert HEADLINE_QUANTITIES == (
        "failure_incidence",
        "restricted_mean_survival",
        "min_headroom_q05",
        "incidence_difference",
    )


def test_flat_path_anatomy() -> None:
    group = plan().group("A")
    cells = group.design.cells
    assert all(not c.stochastic and c.shock is not None and c.shock.is_flat for c in cells)
    lattice = [c for c in cells if not isinstance(c.funding, FundingRegimeRef)]
    base = [c for c in lattice if c.terms.is_reference and c.standby_limit in (0.0, 5.0)]
    assert len(base) == 6 * 192 * 5
    assert {c.configuration for c in base} == set(CONFIGURATION_FAMILY)
    terms = [c for c in lattice if not c.terms.is_reference]
    assert len(terms) == 10 * 192 * 2
    assert len([c for c in lattice if c.standby_limit == 10.0]) == 96 * 2
    assert len(cells) == 9902


def test_resilience_cells_paths_and_headline_blocks() -> None:
    group = plan().group("C")
    cells = group.design.cells
    assert len(RESILIENCE_POINTS) == 22 and len(cells) == 88
    assert [c.policy for c in cells[:4]] == ["no_sales", "waterfall", "buffer", "borrowed_buffer"]
    first = [cells[4 * i] for i in range(4)]
    assert [(c.configuration, c.funding.key, c.covariance) for c in first] == [
        (p.configuration, f"regime:{p.regime}", p.covariance) for _, p in HEADLINE_CELLS
    ]
    plans = plan().plans()
    for cell in cells:
        (spec,) = plans[cell.key]
        assert isinstance(spec, PathPlan)
    h1 = plans[HEADLINE["H1"].cell("waterfall").key][0]
    assert isinstance(h1, PathPlan)
    assert h1.block_positions() == ((0, 4000), (4000, 6000), (6000, 8000))
    cash = next(
        p
        for p in RESILIENCE_POINTS
        if p.configuration == "lev14-cash20" and p.regime == "tightened"
    )
    assert resilience_blocks(cash) == (4000,)
    assert counts()["C"].path_runs == {"rule": 280_000}
    assert len(group.design.contrasts) == 22 * 6


def test_reverse_stress_searches_and_direction_sets() -> None:
    searches = plan().searches()
    parts = Counter(s.part for s in searches)
    assert parts == {"named": 192, "frontier": 368, "one_day": 48, "terms": 22, "optimised": 8}
    sets = Counter(s.sobol for s in searches)
    assert sets == {256: 592, 1024: 46}
    named = set(named_lattice_points(lattice()))
    for work in searches:
        large = (
            work.target.configuration == REFERENCE_CONFIGURATION
            and work.target.policy in ("waterfall", "buffer", "borrowed_buffer")
            and work.target.ramp_days == 5
            and work.target.funding in named
        )
        assert (work.sobol == 1024) == large
        assert work.flat_cell == work.target.cell(MarketShock.flat())
    keys = [s.key for s in searches]
    index = {k: i for i, k in enumerate(keys)}
    for work in searches:
        for key in work.after:
            assert index[key] < index[work.key]
            assert searches[index[key]].sobol == work.sobol
    optimised = [s for s in searches if s.target.policy == OPTIMISED_POLICY]
    assert {s.target.standby_limit for s in optimised} == {5.0}
    assert {s.target.configuration for s in optimised} == {REFERENCE_CONFIGURATION, "lev64-cash10"}


def test_contract_terms_samples_and_escalation() -> None:
    group = plan().group("D")
    plans = plan().plans()
    variants = [c for c in group.design.cells if not c.terms.is_reference or c.standby_limit != 5.0]
    assert len(variants) == 52
    h1 = [
        c
        for c in variants
        if c.funding == FundingRegimeRef("tightened")
        and c.covariance == "rate_stressed"
        and c.configuration == REFERENCE_CONFIGURATION
    ]
    assert len(h1) == 24
    for cell in h1:
        source, escalation = plans[cell.key]
        assert isinstance(source, TargetedPlan) and isinstance(escalation, EscalationPlan)
        assert source.design.lowest_headroom == 500 and source.design.random_paths == 1000
        assert source.design.certainty_cap is None
    severe = [c for c in variants if c.funding == FundingRegimeRef("severe")]
    assert len(severe) == 24
    for cell in severe:
        source, escalation = plans[cell.key]
        assert isinstance(source, RandomPlan) and source.design.paths == 2000
        assert isinstance(escalation, EscalationPlan)
    assert counts()["D"].path_runs == {"rule": 91_000}
    assert sum(counts()["D"].escalation_path_runs.values()) == 325_000


def test_tail_law_interaction_and_optimised_designs() -> None:
    plans = plan().plans()
    gaussian = [c for c in plan().group("E").design.cells if c.law == "gaussian"]
    sizes = Counter(_path_count(plans[c.key][0]) for c in gaussian)
    assert sizes == {4000: 6, 2000: 6}
    forced = [c for c in plan().group("F").design.cells if c.default.mode is DefaultMode.FORCED]
    assert len(forced) == 16
    assert {c.default.beta for c in forced} == {0.0, 1.0}
    assert all(not c.default.keep_other_defaults and c.default.dealer == "dealer_a" for c in forced)
    assert {c.covariance for c in forced} == {"full", "rate_stressed"}
    optimised = [c for c in plan().group("G").design.cells if c.policy == OPTIMISED_POLICY]
    assert len(optimised) == 8
    h1 = plans[HEADLINE["H1"].cell(OPTIMISED_POLICY).key][0]
    assert isinstance(h1, TargetedPlan)
    assert (h1.design.certainty_cap, h1.design.random_paths, h1.design.lowest_headroom) == (
        500,
        600,
        500,
    )
    assert counts()["G"].path_runs == {"rolling_horizon": 4400}
    contrasts = Counter(c.factor for c in plan().group("G").design.contrasts)
    assert contrasts == {Factor.POLICY: 12, Factor.SENSITIVITY: 4}


def test_catalogue_sensitivities_and_entries_not_computed() -> None:
    group = plan().group("H")
    assert len(group.design.deterministic_cells) == 42 * 8 * 6 * 5
    sensitivities = [c for c in group.design.stochastic_cells if not c.sensitivity.is_reference]
    assert len(sensitivities) == 8
    assert {_path_count(plan().plans()[c.key][0]) for c in sensitivities} == {500}
    assert len(group.not_computed) == 4
    assert plan().group("I").design.cells == () and plan().group("J").design.cells == ()


def test_digest_is_stable_and_trial_plans_cover_every_group() -> None:
    assert plan().digest == load_plan(ROOT, DESIGN_SCALE).digest
    trial = load_plan(ROOT, trial_scale())
    assert trial.digest != plan().digest
    found = {c.letter: c for c in trial.counts()}
    for letter in ("A", "C", "D", "E", "F", "G", "H"):
        assert found[letter].cells > 0
    assert set(found["B"].searches) == {16}
    h1 = trial.plans()[HEADLINE["H1"].cell("waterfall").key][0]
    assert isinstance(h1, PathPlan) and h1.block_positions() == ((0, 40), (40, 60), (60, 80))
    with pytest.raises(StudyError):
        StudyScale(path_fraction=0.0)
    with pytest.raises(StudyError):
        StudyScale(lattice_points=2)


def test_reproduction_sample_is_a_seeded_draw_of_the_plan() -> None:
    first = draw_sample(plan())
    assert first == draw_sample(plan())
    assert len(first.paths) == 96 and len(first.scenarios) == 24 and len(first.searches) == 3
    keys = {c.key for c in plan().cells()}
    assert all(cell in keys for cell, _ in first.paths)
    assert all(0.0 <= rank < 1.0 for _, rank in first.paths)
    other = draw_sample(load_plan(ROOT, trial_scale()))
    assert other.plan != first.plan
