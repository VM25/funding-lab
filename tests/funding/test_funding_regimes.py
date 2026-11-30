"""Funding conditions by day, their notices, what a policy sees of them, and the
funding-conditions component on the event engine.

Regime table (onset day 5): normal rolls and renews everything at 5%; tightened rolls 0.5
on the onset day, withdraws uncommitted availability from onset, applies 7% from day 6 and
stressed liquidation costs from day 5; severe rolls 0.25, does not renew tranches noticed
on or after onset, applies 10% from day 6, severe costs from day 5 and a 1.5 multiplier
notified on day 5 and effective on day 6. Complete withdrawal rolls nothing on day 5 and
withdraws availability, other terms normal.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from funding_testing import (
    ONSET,
    RecordingPolicy,
    conditions,
    config_with,
    funding_lattice,
    funding_regimes,
    open_plain_funding,
    plain_config,
    reference_config,
    run,
)

from marginbound.config.schema import CostLevel, FundConfig
from marginbound.funding.actions import FUNDING_CONDITIONS
from marginbound.funding.regimes import (
    COMPLETE_WITHDRAWAL,
    FUNDING_SUBJECTS,
    IA_MULTIPLIER,
    OVERNIGHT_ROLLOVER,
    REPO_HAIRCUT,
    TERM_RENEWAL,
    UNCOMMITTED_AVAILABILITY,
    FundingConditions,
    FundingConditionsComponent,
    FundingConditionsError,
    NotifiedFunding,
    TermMaturity,
)
from marginbound.institution.positions import EventPosition
from marginbound.margin.independent import requirement_on
from marginbound.simulation import Action, Notice, Observation, PathStatus

DAYS = range(1, 31)


@pytest.mark.parametrize(
    ("name", "rollover", "availability", "haircut", "cost", "multiplier"),
    [
        ("normal", (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (0.05, 0.05, 0.05), "normal", 1.0),
        ("tightened", (1.0, 0.5, 1.0), (1.0, 0.0, 0.0), (0.05, 0.05, 0.07), "stressed", 1.0),
        ("severe", (1.0, 0.25, 1.0), (1.0, 0.0, 0.0), (0.05, 0.05, 0.10), "severe", 1.5),
        (COMPLETE_WITHDRAWAL, (1.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.05, 0.05, 0.05), "normal", 1.0),
    ],
)
def test_terms_on_the_day_before_onset_the_onset_day_and_after(
    name: str,
    rollover: tuple[float, float, float],
    availability: tuple[float, float, float],
    haircut: tuple[float, float, float],
    cost: str,
    multiplier: float,
) -> None:
    funding = conditions(name)
    days = (ONSET - 1, ONSET, ONSET + 1)
    assert tuple(funding.overnight_rollover_on(d) for d in days) == rollover
    assert tuple(funding.uncommitted_availability_on(d) for d in days) == availability
    assert tuple(funding.repo_haircut_on(d) for d in days) == haircut
    assert funding.liquidation_cost_on(ONSET - 1) is CostLevel.NORMAL
    assert funding.liquidation_cost_on(ONSET) is CostLevel(cost)
    for dealer in ("dealer_a", "dealer_b"):
        assert funding.ia_multiplier_on(dealer, ONSET) == 1.0
        assert funding.ia_multiplier_on(dealer, ONSET + 1) == multiplier
    assert funding.overnight_rollover_on(30) == 1.0
    assert funding.standby_limit == 5.0


def test_term_maturities_and_renewal_notices() -> None:
    normal = conditions("normal")
    assert normal.maturities == (
        TermMaturity("term_1", 10, 8, True, 20),
        TermMaturity("term_1", 20, 18, True, 30),
        TermMaturity("term_2", 20, 18, True, 30),
        TermMaturity("term_1", 30, 28, True, 40),
        TermMaturity("term_2", 30, 28, True, 40),
    )
    severe = conditions("severe")
    assert severe.maturities == (
        TermMaturity("term_1", 10, 8, False, None),
        TermMaturity("term_2", 20, 18, False, None),
    )
    assert severe.maturities_on(10) == (TermMaturity("term_1", 10, 8, False, None),)
    assert severe.maturity("term_2", 20) == TermMaturity("term_2", 20, 18, False, None)
    assert severe.maturity("term_2", 30) is None
    assert severe.term_renewed(4) and not severe.term_renewed(5)
    for notice_days, notice_day in ((0, 10), (1, 9)):
        early = conditions("severe", renewal_notice_days=notice_days)
        assert early.maturities[0] == TermMaturity("term_1", 10, notice_day, False, None)


def test_notices_of_each_day() -> None:
    severe = conditions("severe")
    assert [(n.subject, n.value) for n in severe.notices(4)] == [
        (OVERNIGHT_ROLLOVER, 1.0),
        (UNCOMMITTED_AVAILABILITY, 1.0),
    ]
    assert [(n.subject, n.value) for n in severe.notices(5)] == [
        (OVERNIGHT_ROLLOVER, 0.25),
        (UNCOMMITTED_AVAILABILITY, 0.0),
        (REPO_HAIRCUT, (6, 0.1)),
        (IA_MULTIPLIER, ("dealer_a", 6, 1.5)),
        (IA_MULTIPLIER, ("dealer_b", 6, 1.5)),
    ]
    assert [(n.subject, n.value) for n in severe.notices(8)][2:] == [
        (TERM_RENEWAL, ("term_1", 10, False, None))
    ]
    assert [n.subject for n in conditions(COMPLETE_WITHDRAWAL).notices(5)] == [
        OVERNIGHT_ROLLOVER,
        UNCOMMITTED_AVAILABILITY,
    ]
    assert severe.notified_by(5, EventPosition.SCHEDULED_FLOWS) == tuple(
        n for d in range(1, 5) for n in severe.notices(d)
    )
    assert severe.notified_by(5, EventPosition.DECISION)[-5:] == severe.notices(5)


def test_named_regimes_equal_their_lattice_points() -> None:
    config = plain_config()
    for regime in funding_regimes().regimes:
        from_regime = FundingConditions.from_regime(funding_regimes(), regime.name, config)
        from_point = FundingConditions.from_named_point(funding_lattice(), regime.name, config)
        for day in DAYS:
            assert from_regime.notices(day) == from_point.notices(day)
            assert from_regime.liquidation_cost_on(day) is from_point.liquidation_cost_on(day)
            assert from_regime.repo_haircut_on(day) == from_point.repo_haircut_on(day)


def test_a_lattice_point_with_its_standby_limit() -> None:
    point = FundingConditions.from_lattice(
        funding_lattice(),
        plain_config(),
        overnight_rollover=0.0,
        repo_haircut=0.1,
        uncommitted_availability=1.0,
        term_renewal=True,
        ia_multiplier=1.5,
        standby_limit=0.0,
    )
    assert point.name == "rho0-h10-k1-renew-m1.5-s0"
    assert point.standby_limit == 0.0
    assert point.liquidation_cost_on(ONSET) is CostLevel.SEVERE
    assert point.overnight_rollover_on(ONSET) == 0.0
    assert point.uncommitted_availability_on(ONSET) == 1.0


def test_normal_conditions_change_nothing() -> None:
    normal = FundingConditions.normal_conditions(plain_config())
    assert normal.haircut_change is None and normal.multiplier_changes == ()
    assert all(normal.overnight_rollover_on(d) == 1.0 for d in DAYS)
    assert all(normal.liquidation_cost_on(d) is CostLevel.NORMAL for d in DAYS)


def test_what_a_policy_sees_is_only_what_has_been_notified() -> None:
    config = plain_config()
    severe, normal = conditions("severe"), conditions("normal")
    before = [_as_notices(severe.notified_by(4, EventPosition.DECISION))]
    same = [_as_notices(normal.notified_by(4, EventPosition.DECISION))]
    seen_severe = NotifiedFunding.from_notices(before[0], config, 4)
    seen_normal = NotifiedFunding.from_notices(same[0], config, 4)
    assert seen_severe == seen_normal
    assert seen_severe.repo_haircut(6) == 0.05
    assert seen_severe.renewal("term_1", 10) is None
    after = NotifiedFunding.from_notices(
        _as_notices(severe.notified_by(5, EventPosition.DECISION)), config, 5
    )
    assert after != NotifiedFunding.from_notices(
        _as_notices(normal.notified_by(5, EventPosition.DECISION)), config, 5
    )
    assert after.overnight_rollover() == 0.25
    assert after.uncommitted_availability() == 0.0
    assert (after.repo_haircut(5), after.repo_haircut(6)) == (0.05, 0.1)
    assert after.ia_multiplier("dealer_a", 5) == 1.0
    assert after.ia_multiplier("dealer_a", 6) == 1.5
    late = NotifiedFunding.from_notices(
        _as_notices(severe.notified_by(8, EventPosition.DECISION)), config, 8
    )
    assert late.renewal("term_1", 10) == TermMaturity("term_1", 10, 8, False, None)
    assert late.overnight_rollover() == 1.0


def _as_notices(notices: Sequence[object]) -> tuple[Notice, ...]:
    from marginbound.funding.regimes import FundingNotice

    result = []
    for notice in notices:
        assert isinstance(notice, FundingNotice)
        result.append(
            Notice(
                notice.day,
                EventPosition.NOTIFICATIONS,
                FUNDING_CONDITIONS,
                notice.subject,
                notice.value,
            )
        )
    return tuple(result)


def test_notices_of_other_sources_are_ignored_and_malformed_ones_refused() -> None:
    config = plain_config()
    other = Notice(3, EventPosition.NOTIFICATIONS, "repo", OVERNIGHT_ROLLOVER, 0.0)
    assert NotifiedFunding.from_notices((other,), config, 3).overnight_rollover() is None
    bad = Notice(3, EventPosition.NOTIFICATIONS, FUNDING_CONDITIONS, REPO_HAIRCUT, 0.07)
    with pytest.raises(FundingConditionsError):
        NotifiedFunding.from_notices((bad,), config, 3)


def test_invalid_conditions_are_refused() -> None:
    config = plain_config()
    with pytest.raises(FundingConditionsError):
        conditions("no_such_regime")
    with pytest.raises(FundingConditionsError):
        FundingConditions.from_regime(funding_regimes(), "unknown", config)
    with pytest.raises(FundingConditionsError):
        FundingConditions.build(
            config,
            name="early",
            onset_day=1,
            overnight_rollover_onset=1.0,
            overnight_rollover_after=1.0,
            uncommitted_availability=1.0,
            availability_lag_days=0,
            term_renewal=True,
            repo_haircut=0.07,
            haircut_lag_days=0,
            liquidation_cost=CostLevel.NORMAL,
            liquidation_lag_days=0,
            ia_multiplier=None,
            ia_notice_offset_days=0,
        )
    with pytest.raises(FundingConditionsError):
        conditions("normal").overnight_rollover_on(0)
    collided = config_with(config, {"repo.tranches.1.tranche_id": "incremental"})
    with pytest.raises(FundingConditionsError):
        conditions("normal", collided)
    with pytest.raises(FundingConditionsError):
        conditions("normal").check_configuration(config_with(config, {"repo.haircut": 0.06}))
    conditions("normal", reference_config()).check_configuration(reference_config())


# On the event engine --------------------------------------------------------------------


def _terms(observation: Observation) -> dict[str, object]:
    return dict(observation.terms[FUNDING_CONDITIONS])


def test_the_component_gives_the_notices_and_its_terms_in_force() -> None:
    opened = open_plain_funding()
    policy = RecordingPolicy()
    record = run(opened, (), policy, conditions("severe"))
    assert record.status is PathStatus.VALID
    by_day = {observation.day: observation for observation in policy.observations}
    day4, day5 = _terms(by_day[4]), _terms(by_day[5])
    assert day4["overnight_rollover"] == 1.0
    assert day4["repo_haircut_next_day"] == 0.05
    assert day4["liquidation_cost"] == "normal"
    assert day4["equity_daily_limit"] is None
    assert day5["overnight_rollover"] == 0.25
    assert day5["uncommitted_availability"] == 0.0
    assert (day5["repo_haircut"], day5["repo_haircut_next_day"]) == (0.05, 0.1)
    assert day5["liquidation_cost"] == "severe"
    assert day5["equity_daily_limit_fraction"] == 0.5
    units = opened.state.portfolio.opening_quantity("EQ")
    assert day5["equity_daily_limit"] == pytest.approx(0.5 * units, abs=1e-12)
    assert day5["standby_limit"] == 5.0
    subjects = {n.subject for n in by_day[30].notices}
    assert subjects <= set(FUNDING_SUBJECTS)
    assert by_day[5].notices[-5:] == _as_notices(conditions("severe").notices(5))


def test_a_decision_before_onset_does_not_depend_on_the_regime() -> None:
    first, second = RecordingPolicy(_noop), RecordingPolicy(_noop)
    run(open_plain_funding(), (), first, conditions("normal"))
    run(open_plain_funding(), (), second, conditions("severe"))
    limit = ONSET - 1
    assert [o.as_record() for o in first.observations[:limit]] == [
        o.as_record() for o in second.observations[:limit]
    ]
    assert first.observations[ONSET - 1].as_record() != second.observations[ONSET - 1].as_record()


def _noop(observation: Observation) -> Sequence[Action]:
    return ()


def test_conditions_for_another_configuration_give_invalid_input() -> None:
    other = config_with(plain_config(), {"repo.haircut": 0.06})
    record = run(open_plain_funding(), (), None, conditions("normal", other))
    assert record.status is PathStatus.INVALID_INPUT


def test_runs_are_deterministic() -> None:
    first = run(open_plain_funding(), (), None, conditions("tightened"))
    second = run(open_plain_funding(), (), None, conditions("tightened"))
    assert first == second
    assert conditions("severe").as_record() == conditions("severe").as_record()
    assert isinstance(FundingConditionsComponent(conditions("normal")).name, str)


def _built(config: FundConfig, onset: int, *, renew: bool) -> FundingConditions:
    return FundingConditions.build(
        config,
        name="probe",
        onset_day=onset,
        overnight_rollover_onset=1.0,
        overnight_rollover_after=1.0,
        uncommitted_availability=1.0,
        availability_lag_days=0,
        term_renewal=renew,
        repo_haircut=config.repo.haircut,
        haircut_lag_days=0,
        liquidation_cost=CostLevel.NORMAL,
        liquidation_lag_days=0,
        ia_multiplier=None,
        ia_notice_offset_days=0,
    )


@pytest.mark.parametrize("onset", [1, 2, 3])
def test_a_notice_due_before_day_one_counts_as_given_before_onset(onset: int) -> None:
    """Term 1 matures on day 2 (2026-01-05) with two days' notice: the notice falls due at
    or before the as-of date, before any onset. It is given on day 1 and the tranche is
    renewed as under normal terms, for an onset on day 1 as for a later one, although the
    scenario does not renew."""
    config = config_with(
        plain_config(),
        {"repo.tranches.1.maturity.date": "2026-01-05", "repo.tranches.1.maturity.day": 2},
    )
    maturity = _built(config, onset, renew=False).maturity("term_1", 2)
    assert maturity == TermMaturity("term_1", 2, 1, True, 2 + config.repo.renewal_term_days)


def test_a_notice_on_day_one_at_onset_one_follows_the_scenario() -> None:
    """A notice that falls on day 1 itself, with onset on day 1, is given on or after onset:
    the scenario's non-renewal applies."""
    config = config_with(
        plain_config(),
        {"repo.tranches.1.maturity.date": "2026-01-06", "repo.tranches.1.maturity.day": 3},
    )
    assert _built(config, 1, renew=False).maturity("term_1", 3) == TermMaturity(
        "term_1", 3, 1, False, None
    )


@pytest.mark.parametrize(
    ("name", "stressed"), [("normal", 1.02), ("tightened", 1.02), ("severe", 1.5)]
)
def test_a_contractual_multiplier_is_kept_unless_the_scenario_stresses_it(
    name: str, stressed: float
) -> None:
    """Dealer A's agreement sets a multiplier of 1.02. The normal and tightened regimes,
    at the normal multiplier of 1.0, leave it in force after onset; the severe regime
    stresses it to 1.5, effective the day after onset. Dealer B keeps 1.0 or moves to 1.5."""
    config = config_with(plain_config(), {"agreements.0.independent_amount.multiplier": 1.02})
    funding = conditions(name, config)
    days = (1, ONSET, ONSET + 1, ONSET + 2)
    assert [funding.ia_multiplier_on("dealer_a", d) for d in days] == [
        1.02,
        1.02,
        stressed,
        stressed,
    ]
    assert [requirement_on(config, "dealer_a", d, funding) for d in days] == pytest.approx(
        [3.672, 3.672, 3.60 * stressed, 3.60 * stressed]
    )
    expected_b = 1.5 if name == "severe" else 1.0
    assert funding.ia_multiplier_on("dealer_b", ONSET + 1) == expected_b
    if name != "severe":
        assert [c for c in funding.multiplier_changes if c.dealer == "dealer_a"] == []


def test_no_scenario_lowers_a_contractual_multiplier() -> None:
    config = config_with(plain_config(), {"agreements.0.independent_amount.multiplier": 2.0})
    funding = conditions("severe", config)
    assert funding.ia_multiplier_on("dealer_a", ONSET + 1) == 2.0
    assert funding.ia_multiplier_on("dealer_b", ONSET + 1) == 1.5
