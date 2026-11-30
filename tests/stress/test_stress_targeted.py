"""Targeted and random paired samples: strata against hand-built summaries (sizes,
inclusion probabilities, the cap, ties), reproducibility of the keyed draws, the escalation
rule, the remainder bound, and variant cells run by the study runner on the sampled
identifiers, extended when the rule applies, identical for any worker count and resumed
without repeating work."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import math
import shutil
from collections.abc import Collection

import numpy as np
import pytest
from stress_testing import run_reference_block, stochastic_cell, summaries_identical
from test_stress_runner_resolvers import ReferenceResolver, study_files

from marginbound.simulation.records import PathStatus
from marginbound.stress.cells import Cell, DesignGroup, PathRole, role_path_ids
from marginbound.stress.runner import (
    CellStatus,
    PlanSpec,
    RunnerError,
    StudyOutcome,
    StudyRunner,
    read_cell_rows,
    stored_plan,
)
from marginbound.stress.sampling import PathPlan, block_plan, local_ids
from marginbound.stress.storage import StudyStore
from marginbound.stress.summary import STATUS_CODES, SummaryArray, empty_summary, failure_mask
from marginbound.stress.targeted import (
    CONTRACT_TERM_SAMPLE,
    FORECAST_SAMPLE,
    OPTIMISED_COST_SAMPLE,
    OPTIMISED_SAMPLE,
    SEVERE_TERM_SAMPLE,
    STANDBY_SAMPLE,
    EscalationPlan,
    PathSample,
    RandomDesign,
    RandomPlan,
    Stratum,
    TargetedDesign,
    TargetedError,
    TargetedPlan,
    draw_random,
    draw_targeted,
    escalation_decision,
    population_digest,
    remainder_bound,
    sample_generator,
    sampled_arm_plans,
    stored_sample,
)

VALID = STATUS_CODES[PathStatus.VALID]
FAILED = STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
BROKEN = STATUS_CODES[PathStatus.COMPUTATIONAL_ERROR]
HOLDER = stochastic_cell("waterfall", "tightened", "rate_stressed")
DESIGN = TargetedDesign("small", ("waterfall", "buffer"), "waterfall", 5, 10)


def arm(
    n: int, failing: Collection[int], headroom: list[float], broken: Collection[int] = ()
) -> SummaryArray:
    """Hand-built summary rows of final-role paths ``0 .. n-1``."""
    rows = empty_summary(n)
    rows["path_id"] = role_path_ids(PathRole.FINAL, 0, n)
    rows["status"] = [
        BROKEN if i in broken else FAILED if i in failing else VALID for i in range(n)
    ]
    rows["min_headroom"] = [math.nan if i in broken else h for i, h in enumerate(headroom)]
    return rows


def references() -> dict[str, SummaryArray]:
    """Forty paths: waterfall fails on 3, 10 and 20 (headroom -5), buffer on 10 and 33;
    waterfall headroom is the path index otherwise, with paths 1 and 2 tied; path 39 has a
    computational status under waterfall."""
    headroom = [float(i) for i in range(40)]
    headroom[2] = 1.0
    for i in (3, 10, 20):
        headroom[i] = -5.0
    return {
        "waterfall": arm(40, {3, 10, 20}, headroom, {39}),
        "buffer": arm(40, {10, 33}, [float(i) for i in range(40)]),
    }


def ids(*local: int) -> list[int]:
    return [int(v) for v in np.concatenate([role_path_ids(PathRole.FINAL, i, 1) for i in local])]


# Strata ------------------------------------------------------------------------------------


def test_targeted_strata_sizes_probabilities_and_ties() -> None:
    sample = draw_targeted(DESIGN, references(), holder=HOLDER)
    assert sample.name == "targeted.small" and sample.holder == HOLDER.key
    certainty = sample.stratum(Stratum.CERTAINTY)
    random_stratum = sample.stratum(Stratum.RANDOM)
    # Failures under either policy (3, 10, 20, 33) and the five lowest headroom under
    # waterfall (3, 10, 20, then 0 and 1; path 2 ties path 1 and loses on its identifier).
    assert list(sample.stratum_ids(Stratum.CERTAINTY)) == ids(0, 1, 3, 10, 20, 33)
    assert (certainty.population, certainty.sampled, certainty.taken_whole) == (6, 6, True)
    assert certainty.inclusion_probability == 1.0
    assert (random_stratum.population, random_stratum.sampled) == (34, 10)
    assert random_stratum.inclusion_probability == 10 / 34 and not random_stratum.taken_whole
    drawn = sample.stratum_ids(Stratum.RANDOM)
    assert drawn.shape == (10,) and not set(drawn) & set(ids(0, 1, 3, 10, 20, 33))
    assert list(sample.path_ids) == sorted(sample.path_ids) and len(sample.path_ids) == 16
    for path, stratum, probability in zip(
        sample.path_ids, sample.path_strata, sample.inclusion, strict=True
    ):
        assert probability == (1.0 if stratum == "certainty" else 10 / 34)
        assert (path in drawn) == (stratum == "random")
    assert np.allclose(sample.weights[np.asarray(sample.path_strata) == "random"], 3.4)
    assert sample.criteria["failing_by_policy"] == {"waterfall": 3, "buffer": 2}
    assert sample.criteria["failing_any"] == 4 and sample.criteria["lowest_headroom"] == 5
    assert sample.criteria["headroom_threshold"] == 1.0
    assert sample.criteria["non_financial_by_policy"] == {"waterfall": 1, "buffer": 0}
    assert sample.population_count == 40
    assert sample.population_digest == population_digest(role_path_ids(PathRole.FINAL, 0, 40))


def test_the_cap_samples_the_certainty_stratum_with_equal_probability() -> None:
    capped = TargetedDesign("capped", ("waterfall", "buffer"), "waterfall", 5, 10, certainty_cap=4)
    sample = draw_targeted(capped, references(), holder=HOLDER)
    certainty = sample.stratum(Stratum.CERTAINTY)
    assert (certainty.population, certainty.sampled) == (6, 4)
    assert certainty.inclusion_probability == 4 / 6 and not certainty.taken_whole
    assert set(sample.stratum_ids(Stratum.CERTAINTY)) <= set(ids(0, 1, 3, 10, 20, 33))
    assert np.allclose(sample.stratum_inclusion(Stratum.CERTAINTY), 4 / 6)
    # The random stratum is drawn from the paths outside the whole certainty stratum.
    assert sample.stratum(Stratum.RANDOM).population == 34
    whole = TargetedDesign("whole", ("waterfall", "buffer"), "waterfall", 5, 100)
    everything = draw_targeted(whole, references(), holder=HOLDER)
    rest = everything.stratum(Stratum.RANDOM)
    assert (rest.sampled, rest.inclusion_probability, rest.taken_whole) == (34, 1.0, True)
    assert len(everything.path_ids) == 40


def test_draws_are_reproducible_keyed_and_independent_of_order() -> None:
    first = draw_targeted(DESIGN, references(), holder=HOLDER)
    again = draw_targeted(DESIGN, references(), holder=HOLDER)
    assert first == again and first.digest == again.digest
    reordered = dict(reversed(list(references().items())))
    assert draw_targeted(DESIGN, reordered, holder=HOLDER).path_ids == first.path_ids
    other_holder = stochastic_cell("waterfall", "tightened", "full")
    moved = draw_targeted(DESIGN, references(), holder=other_holder)
    assert moved.path_ids != first.path_ids
    seeded = draw_targeted(DESIGN, references(), holder=HOLDER, root_seed=7)
    assert seeded.path_ids != first.path_ids
    a = sample_generator(HOLDER, "x", Stratum.RANDOM).random(4)
    b = sample_generator(HOLDER, "x", Stratum.CERTAINTY).random(4)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, sample_generator(HOLDER, "x", "random").random(4))


def test_targeted_inputs_are_checked() -> None:
    with pytest.raises(TargetedError):
        draw_targeted(DESIGN, {"waterfall": references()["waterfall"]}, holder=HOLDER)
    shifted = references()
    shifted["buffer"] = shifted["buffer"].copy()
    shifted["buffer"]["path_id"] = role_path_ids(PathRole.FINAL, 1, 40)
    with pytest.raises(TargetedError):
        draw_targeted(DESIGN, shifted, holder=HOLDER)
    with pytest.raises(TargetedError):
        TargetedDesign("Bad", ("waterfall",), "waterfall", 5, 10)
    with pytest.raises(TargetedError):
        TargetedDesign("t", ("waterfall", "waterfall"), "waterfall", 5, 10)
    with pytest.raises(TargetedError):
        TargetedDesign("t", ("waterfall",), "waterfall", 0, 10)
    with pytest.raises(TargetedError):
        RandomDesign("r", 0)


def test_declared_designs() -> None:
    assert CONTRACT_TERM_SAMPLE.failure_policies == ("waterfall", "buffer")
    assert (CONTRACT_TERM_SAMPLE.lowest_headroom, CONTRACT_TERM_SAMPLE.random_paths) == (500, 1000)
    assert CONTRACT_TERM_SAMPLE.certainty_cap is None and CONTRACT_TERM_SAMPLE.escalate
    assert OPTIMISED_SAMPLE.failure_policies == ("waterfall", "buffer", "borrowed_buffer")
    assert (OPTIMISED_SAMPLE.lowest_headroom, OPTIMISED_SAMPLE.random_paths) == (500, 600)
    assert OPTIMISED_SAMPLE.certainty_cap == 500 and not OPTIMISED_SAMPLE.escalate
    assert OPTIMISED_SAMPLE.policies == ("waterfall", "buffer", "borrowed_buffer")
    assert (SEVERE_TERM_SAMPLE.paths, STANDBY_SAMPLE.paths, OPTIMISED_COST_SAMPLE.paths) == (
        2_000,
        2_000,
        300,
    )
    assert FORECAST_SAMPLE.paths == 200 and FORECAST_SAMPLE.within is Stratum.CERTAINTY


def test_random_samples_whole_and_within_a_stratum() -> None:
    population = role_path_ids(PathRole.FINAL, 0, 40)
    plain = draw_random(RandomDesign("r", 10), population, holder=HOLDER)
    (stratum,) = plain.strata
    assert (stratum.population, stratum.sampled, stratum.inclusion_probability) == (40, 10, 0.25)
    assert len(plain.path_ids) == 10 and set(plain.inclusion) == {0.25}
    assert plain == draw_random(RandomDesign("r", 10), population, holder=HOLDER)
    parent = draw_targeted(DESIGN, references(), holder=HOLDER)
    nested = draw_random(
        RandomDesign("f", 4, Stratum.CERTAINTY), population, holder=HOLDER, parent=parent
    )
    assert set(nested.path_ids) <= set(parent.stratum_ids(Stratum.CERTAINTY))
    assert nested.strata[0].inclusion_probability == 4 / 6
    assert nested.criteria["parent_digest"] == parent.digest
    capped = draw_targeted(
        TargetedDesign("capped", ("waterfall", "buffer"), "waterfall", 5, 10, certainty_cap=4),
        references(),
        holder=HOLDER,
    )
    deeper = draw_random(
        RandomDesign("f", 2, Stratum.CERTAINTY), population, holder=HOLDER, parent=capped
    )
    assert deeper.strata[0].inclusion_probability == pytest.approx((4 / 6) * (2 / 4))
    with pytest.raises(TargetedError):
        draw_random(RandomDesign("f", 4, Stratum.CERTAINTY), population, holder=HOLDER)
    with pytest.raises(TargetedError):
        draw_random(
            RandomDesign("f", 4, Stratum.CERTAINTY), population[:39], holder=HOLDER, parent=parent
        )


def test_remainder_bound() -> None:
    assert remainder_bound(7_000, 8_000, 1_000) == pytest.approx(
        (7_000 / 8_000) * (1.0 - 0.05 ** (1.0 / 1_000))
    )
    assert remainder_bound(0, 8_000, 0) == 0.0
    assert remainder_bound(10, 40, 0) == 0.25
    with pytest.raises(TargetedError):
        remainder_bound(10, 5, 1)
    with pytest.raises(TargetedError):
        remainder_bound(10, 40, 11)


def test_sample_state_round_trip_and_plan() -> None:
    sample = draw_targeted(DESIGN, references(), holder=HOLDER)
    assert PathSample.from_state(sample.as_state()) == sample
    tampered = {**sample.as_state(), "inclusion": [1.0] * len(sample.path_ids)}
    with pytest.raises(TargetedError):
        PathSample.from_state(tampered)
    plan = sample.plan()
    assert plan.name == "targeted.small" and plan.kind == "selection"
    assert np.array_equal(plan.path_ids, sample.ids())
    assert HOLDER.short_hash in plan.origin and sample.digest[:16] in plan.origin


# Escalation --------------------------------------------------------------------------------


def test_escalation_rule_on_the_random_stratum() -> None:
    sample = draw_targeted(DESIGN, references(), holder=HOLDER)
    reference = references()["waterfall"].copy()
    reference["status"][39] = VALID
    selected = np.isin(reference["path_id"], sample.ids())
    variant = reference[selected].copy()
    # A change on a certainty path does not count.
    certain = np.flatnonzero(np.isin(variant["path_id"], sample.stratum_ids(Stratum.CERTAINTY)))
    variant["status"][certain[0]] = VALID if failure_mask(variant)[certain[0]] else FAILED
    quiet = escalation_decision(sample, [(reference, variant)], rule=True)
    assert quiet.changed == () and not quiet.escalate
    assert quiet.compared == 10 and quiet.unknown == 0
    random_rows = np.flatnonzero(np.isin(variant["path_id"], sample.stratum_ids(Stratum.RANDOM)))
    moved = variant.copy()
    target = random_rows[0]
    moved["status"][target] = VALID if failure_mask(moved)[target] else FAILED
    moved["status"][random_rows[1]] = BROKEN
    decision = escalation_decision(sample, [(reference, variant), (reference, moved)], rule=True)
    assert decision.changed == (int(moved["path_id"][target]),)
    assert decision.escalate and decision.compared == 20
    assert decision.unknown == 1
    unruled = escalation_decision(sample, [(reference, moved)], rule=False)
    assert unruled.changed == decision.changed and not unruled.escalate
    assert unruled.as_state()["escalate"] is False
    with pytest.raises(TargetedError):
        escalation_decision(sample, [(reference, np.delete(variant, random_rows[0]))], rule=True)


# Variants on the sample in the study runner -------------------------------------------------

POPULATION = block_plan((8, 4, 4))
SMALL = TargetedDesign("small", ("waterfall", "buffer"), "waterfall", 3, 4, escalate=True)


Plans = dict[str, PlanSpec | tuple[PlanSpec, ...]]


def _study(funding: str, standby: float) -> tuple[list[DesignGroup], Plans, tuple[Cell, ...]]:
    ref_w = stochastic_cell("waterfall", funding, "equity_stressed")
    ref_b = stochastic_cell("buffer", funding, "equity_stressed")
    var_w = ref_w.but(standby_limit=standby)
    var_b = ref_b.but(standby_limit=standby)
    source = TargetedPlan(SMALL, (ref_w, ref_b))
    plans: Plans = {ref_w.key: POPULATION, ref_b.key: POPULATION}
    plans.update(sampled_arm_plans(source, ((ref_w, var_w), (ref_b, var_b))))
    group = DesignGroup(
        "terms", "Standby variant on a targeted sample", (ref_w, ref_b, var_w, var_b)
    )
    return [group], plans, (ref_w, ref_b, var_w, var_b)


def _run(root: Path, funding: str, standby: float, workers: int, pieces: int = 2) -> StudyOutcome:
    groups, plans, _ = _study(funding, standby)
    runner = StudyRunner(StudyStore(root), ReferenceResolver, workers=workers, piece_paths=pieces)
    return runner.run(groups, plans)


def test_variant_runs_on_the_sample_and_is_extended_by_the_rule(tmp_path: Path) -> None:
    outcome = _run(tmp_path / "a", "severe", 0.0, 2)
    _, _, (ref_w, ref_b, var_w, var_b) = _study("severe", 0.0)
    store = StudyStore(tmp_path / "a")
    assert {c.status for c in outcome.cells.values()} == {CellStatus.DONE}
    sample = stored_sample(store, ref_w, "targeted.small")
    assert sample is not None and stored_sample(store, ref_b, "targeted.small") is None
    reference_w = read_cell_rows(store, ref_w)
    reference_b = read_cell_rows(store, ref_b)
    expected = draw_targeted(
        SMALL,
        {"waterfall": reference_w, "buffer": reference_b},
        holder=ref_w,
        name="targeted.small",
    )
    assert sample == expected
    plan = stored_plan(store, var_w, "targeted.small")
    assert plan == sample.plan() == stored_plan(store, var_b, "targeted.small")
    # The variant on the sampled identifiers is the engine on those identifiers.
    full_w = run_reference_block(
        "severe", "equity_stressed", "waterfall", count=16, standby_limit=0.0
    )
    on_sample = read_cell_rows(store, var_w, "targeted.small")
    positions = local_ids(sample.ids())
    assert summaries_identical(on_sample, full_w.summaries[positions])
    # With standby limit 0 under severe funding the variant fails where the reference
    # survives, so a random path changes and the variant runs on every path of the cell.
    decision = store.read_state(var_w, "escalation.small")
    assert decision is not None and decision["escalate"] is True and decision["changed"]
    assert store.read_state(var_b, "escalation.small") == decision
    extension = stored_plan(store, var_w, "escalation.small")
    assert isinstance(extension, PathPlan) and extension.kind == "selection"
    assert extension.path_count == 16 - len(sample.path_ids)
    whole = read_cell_rows(store, var_w, ("targeted.small", "escalation.small"))
    assert summaries_identical(whole, full_w.summaries)
    # The same study on one process gives identical files, and a resumed run repeats nothing.
    _run(tmp_path / "b", "severe", 0.0, 0, pieces=5)
    assert study_files(tmp_path / "a") == study_files(tmp_path / "b")
    again = _run(tmp_path / "a", "severe", 0.0, 2)
    assert again.throughput.path_runs == 0


def test_no_change_leaves_an_empty_extension_and_resumes_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "study"
    _run(root, "normal", 10.0, 2)
    _, _, (ref_w, _, var_w, var_b) = _study("normal", 10.0)
    store = StudyStore(root)
    sample = stored_sample(store, ref_w, "targeted.small")
    assert sample is not None
    decision = store.read_state(var_w, "escalation.small")
    assert decision is not None and decision["changed"] == [] and decision["escalate"] is False
    extension = stored_plan(store, var_w, "escalation.small")
    assert extension is not None and extension.kind == "empty"
    assert read_cell_rows(store, var_b, ("targeted.small", "escalation.small")).shape[0] == len(
        sample.path_ids
    )
    before = study_files(root)
    # Lose the variants' summaries and states but keep the stored sample: the resumed run
    # reuses the sample unchanged and computes the variant paths only.
    copy = tmp_path / "resumed"
    shutil.copytree(root, copy)
    for cell in (var_w, var_b):
        directory = StudyStore(copy).cell_directory(cell)
        for path in directory.iterdir():
            if path.name != "cell.json":
                path.unlink()
    outcome = _run(copy, "normal", 10.0, 1, pieces=4)
    assert outcome.throughput.path_runs == 2 * len(sample.path_ids)
    assert study_files(copy) == before


def test_random_and_nested_plans_in_the_runner(tmp_path: Path) -> None:
    ref_w = stochastic_cell("waterfall", "severe", "equity_stressed")
    ref_b = stochastic_cell("buffer", "severe", "equity_stressed")
    targeted = TargetedPlan(SMALL, (ref_w, ref_b))
    plain = RandomPlan(RandomDesign("plain", 5), ref_w)
    nested = RandomPlan(RandomDesign("nested", 2, Stratum.CERTAINTY), ref_w, parent=targeted)
    var = ref_w.but(standby_limit=0.0)
    other = ref_b.but(standby_limit=0.0)
    plans: Plans = {
        ref_w.key: POPULATION,
        ref_b.key: POPULATION,
        var.key: plain,
        other.key: nested,
    }
    group = DesignGroup("random", "Random samples", (ref_w, ref_b, var, other))
    runner = StudyRunner(StudyStore(tmp_path), ReferenceResolver, workers=0, piece_paths=5)
    outcome = runner.run([group], plans)
    assert {c.status for c in outcome.cells.values()} == {CellStatus.DONE}
    store = StudyStore(tmp_path)
    drawn = stored_sample(store, ref_w, "random.plain")
    assert drawn is not None and drawn.strata[0].inclusion_probability == 5 / 16
    assert read_cell_rows(store, var, "random.plain").shape[0] == 5
    inner = stored_sample(store, ref_w, "random.nested")
    parent = stored_sample(store, ref_w, "targeted.small")
    assert inner is not None and parent is not None
    assert set(inner.path_ids) <= set(parent.stratum_ids(Stratum.CERTAINTY))
    with pytest.raises(TargetedError):
        RandomPlan(RandomDesign("nested", 2, Stratum.CERTAINTY), ref_b, parent=targeted)
    with pytest.raises(TargetedError):
        sampled_arm_plans(nested, ((ref_w, other),), escalation=True)
    escalating = sampled_arm_plans(plain, ((ref_w, var),), escalation=True)[var.key]
    assert [spec.name for spec in escalating] == ["random.plain", "escalation.plain"]
    with pytest.raises(TargetedError):
        RandomDesign("within", 2, Stratum.CERTAINTY, escalate=True)
    with pytest.raises(TargetedError):
        EscalationPlan(targeted, ((stochastic_cell("no_sales"), var),))
    with pytest.raises(TargetedError):
        EscalationPlan(plain, ((stochastic_cell("no_sales", "normal"), var),))
    with pytest.raises(TargetedError):
        TargetedPlan(SMALL, (ref_w,))


def test_variants_in_a_later_session_use_the_stored_reference(tmp_path: Path) -> None:
    _, plans, (ref_w, ref_b, var_w, var_b) = _study("normal", 10.0)
    references_only = [DesignGroup("references", "Reference cells", (ref_w, ref_b))]
    variants_only = [DesignGroup("variants", "Variant cells", (var_w, var_b))]
    variant_plans = {key: plans[key] for key in (var_w.key, var_b.key)}
    runner = StudyRunner(StudyStore(tmp_path / "later"), ReferenceResolver, workers=0)
    with pytest.raises(RunnerError, match="neither in the session nor stored"):
        runner.run(variants_only, variant_plans)
    runner.run(references_only, {ref_w.key: POPULATION, ref_b.key: POPULATION})
    pending = runner.projection(variants_only, variant_plans, occupancy=1.0)
    assert pending.path_runs == {"rule": 2 * (SMALL.lowest_headroom + SMALL.random_paths)}
    outcome = runner.run(variants_only, variant_plans)
    assert {c.status for c in outcome.cells.values()} == {CellStatus.DONE}
    _run(tmp_path / "together", "normal", 10.0, 0)
    assert study_files(tmp_path / "later") == study_files(tmp_path / "together")
