"""The claim register and the study-level records, on constructed results."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from scipy import stats

from marginbound.reporting.claims import (
    ADJUSTED_P_VALUE_UNDERFLOW,
    BY_DESIGN,
    CELL_QUANTITIES,
    DECLARED_QUANTITIES,
    DEPENDENCE_SPREAD_NOT_STORED,
    ESS_NOT_STORED,
    EVERY_PATH,
    EXACT_MCNEMAR,
    FACTOR_QUANTITY,
    FIRST_PATHS,
    FIRST_PATHS_NOTE,
    NO_DEFAULT_CALIBRATION_REASON,
    NOT_APPLICABLE,
    NOT_COMPUTED,
    P_VALUE_UNDERFLOW,
    RESILIENCE_COMPUTED,
    RESILIENCE_GRID,
    SEARCH_FAMILIES,
    UNCONVERGED,
    CellSource,
    Claim,
    ClaimError,
    ContrastSource,
    ConvergenceItem,
    HeadlineEstimate,
    Quantity,
    RecordClaim,
    SearchSource,
    build_register,
    calibration_claims,
    calibration_reweighting,
    cell_sources,
    check_design,
    contrast_envelope,
    contrast_sources,
    convergence,
    credit_loss_claims,
    default_effect_calibration_claims,
    dependence_claims,
    design_claims,
    exposure_claims,
    family_tests,
    group_summary,
    headline_estimates,
    items_for,
    p_value_number,
    paired_headline,
    paired_items_for,
    resilience_restatement,
    search_family_computed,
    short_name,
    sizing_claims,
    sizing_figure_grid,
    stated_p_values,
    stored_calibration_claims,
    with_family_tests,
)
from marginbound.reporting.estimate import (
    NOT_VERIFIED,
    REPORTED,
    cell_aggregate,
    failure_incidence,
    scenario_outcome,
)
from marginbound.reporting.paired import SearchOutcome, compare, sizing_comparison
from marginbound.reporting.weighted import sampled_rows, targeted_compare, targeted_sample
from marginbound.sizing.model import PathOutcomes
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    Contrast,
    DesignGroup,
    Factor,
    FundingRegimeRef,
    LatticePoint,
    MarketShock,
    ReverseTarget,
    Sensitivity,
    SensitivityName,
)
from marginbound.stress.storage import StudyStore
from marginbound.stress.summary import SummaryArray, empty_summary

NAN = math.nan
ROOT = Path(__file__).resolve().parents[2]
DEPENDENCE = ROOT / "data" / "study" / "dependence" / "dependence-eef8544a0bf7623f.json"


def build(n: int, failures: int = 0, start: int = 0) -> SummaryArray:
    a = empty_summary(n)
    a["path_id"] = np.arange(start, start + n)
    a["survival_days"] = 30
    a["censored"] = 1
    for name in ("failure_amount", "unmet_amount", "nav_at_failure", "default_weight"):
        a[name] = NAN
    a["min_headroom"] = np.linspace(1.0, 20.0, n)
    a["nav_horizon"] = 101.0
    a["terminal_free_cash"] = 10.0
    a["terminal_free_cash_net"] = 10.0
    a["funding_cost"] = 0.1
    for i in range(failures):
        a["status"][i] = 1
        a["survival_days"][i] = 10
        a["censored"][i] = 0
        a["failure_day"][i] = 10
        a["failure_class"][i] = 1
        a["failure_counterparty"][i] = 1
        a["failure_position"][i] = 9
        a["unmet_amount"][i] = 0.5
        a["nav_at_failure"][i] = 60.0
        a["min_headroom"][i] = -0.5
        a["terminal_free_cash"][i] = NAN
        a["terminal_free_cash_net"][i] = NAN
    return a


def cell(policy: str = "waterfall", regime: str = "tightened") -> Cell:
    return Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef(regime),
        5.0,
        policy,
        covariance="full",
        law="student_t",
    )


def target() -> ReverseTarget:
    point = LatticePoint(0.5, 0.07, 0.0, True, 1.0)
    return ReverseTarget(REFERENCE_CONFIGURATION, point, 5.0, "waterfall", 1)


def other_reasons(*covered: Quantity) -> dict[Quantity, str]:
    return {q: "not part of this test" for q in DECLARED_QUANTITIES if q not in covered}


# Claims and register -------------------------------------------------------------------------


def test_claim_validation() -> None:
    with pytest.raises(ClaimError):
        Claim("failure_incidence", "x", "a", NOT_COMPUTED, None, None)
    with pytest.raises(ClaimError):
        Claim("failure_incidence", "x", "a", REPORTED, None)
    with pytest.raises(ClaimError):
        Claim("unknown", "x", "a", REPORTED, {"v": 1})
    with pytest.raises(ClaimError):
        Claim("failure_incidence", "x", "a", NOT_VERIFIED, {"v": 1})


def test_register_refuses_a_quantity_with_no_result_or_reason() -> None:
    reasons = other_reasons()
    del reasons[Quantity.DEPENDENCE]
    with pytest.raises(ClaimError, match="dependence"):
        build_register(reasons=reasons)
    reasons[Quantity.DEPENDENCE] = "documented"
    register = build_register(reasons=reasons)
    assert register.claims == ()


def test_register_refuses_a_cell_with_no_result_or_reason() -> None:
    with pytest.raises(ClaimError, match="no stored result"):
        build_register(cells=[CellSource(cell(), None)], reasons=other_reasons())


def test_register_from_a_store(tmp_path: Path) -> None:
    store = StudyStore(tmp_path)
    done, pending, failing = cell("waterfall"), cell("buffer"), cell("borrowed_buffer")
    base = build(200, failures=3)
    store.write_aggregate(done, cell_aggregate(done, base, opening_nav=100.0))
    store.write_state(pending, "status", {"state": "not_computed", "reason": "budget reached"})
    bad = build(200, failures=1)
    bad["status"][150] = 4
    store.write_aggregate(failing, cell_aggregate(failing, bad, opening_nav=100.0))
    computed = Contrast(Factor.POLICY, done, failing)
    missing = Contrast(Factor.POLICY, done, pending)
    result = compare(computed, base, bad, opening_nav=100.0, resamples=50)
    store.write_record(contrast_envelope(result.as_record()), short_name(computed.key))
    group = DesignGroup(
        "demo", "Demo group", (done, pending, failing), contrasts=(computed, missing)
    )
    cells = cell_sources(store, [group])
    contrasts = contrast_sources(store, [group])
    converged = SearchOutcome(target().key, True, True, True, 2.5, 0.01, 0.03, 8.0)
    searches = [SearchSource(target(), converged, target().short_hash)]
    ramp_five = ReverseTarget(REFERENCE_CONFIGURATION, target().funding, 5.0, "waterfall", 5)
    unconverged = SearchSource(
        ramp_five,
        SearchOutcome(ramp_five.key, True, True, False, 3.0, 0.01, 0.03, 8.0),
        ramp_five.short_hash,
    )
    register = build_register(
        cells=cells,
        contrasts=contrasts,
        searches=[*searches, unconverged],
        reasons=other_reasons(
            Quantity.FAILURE_INCIDENCE,
            Quantity.SURVIVAL,
            Quantity.SHORTFALL,
            Quantity.HEADROOM,
            Quantity.SOLVENCY_AT_FAILURE,
            Quantity.NAV,
            Quantity.TERMINAL_LIQUIDITY,
            Quantity.TAIL_ATTRIBUTION,
            Quantity.POLICY_DIFFERENCE,
            Quantity.LEAST_SEVERE_SHOCK,
        ),
    )
    coverage = register.coverage()
    assert coverage["failure_incidence"] == {
        REPORTED: 1,
        NOT_VERIFIED: 1,
        NOT_COMPUTED: 1,
        UNCONVERGED: 0,
        NOT_APPLICABLE: 0,
        BY_DESIGN: 0,
    }
    incidence = next(
        c for c in register.claims if c.quantity == "failure_incidence" and c.subject == done.key
    )
    assert incidence.value is not None
    contractual = incidence.value["contractual"]
    assert isinstance(contractual, dict) and contractual["events"] == 3
    policy = {c.subject: c for c in register.claims if c.quantity == "policy_difference"}
    assert policy[computed.key].status == NOT_VERIFIED
    assert policy[missing.key].status == NOT_COMPUTED
    reason = policy[missing.key].reason
    assert reason is not None and "budget reached" in reason
    assert coverage["least_severe_shock"][UNCONVERGED] == 1
    envelope = register.envelope("run")
    assert envelope.kind == "claim_register"
    summary = group_summary(group, cells, contrasts)
    assert summary.payload["cells_by_status"] == {
        REPORTED: 1,
        NOT_VERIFIED: 1,
        NOT_COMPUTED: 1,
        "pending": 0,
    }
    assert summary.payload["contrasts"] == 2 and summary.payload["contrasts_computed"] == 1
    parts = register.part_envelopes("run")
    assert set(parts) == {c.quantity for c in register.claims}
    index = cast(dict[str, Any], envelope.payload)
    assert index["claims"] == len(register.claims)
    listed = {p["quantity"]: p for p in index["parts"]}
    rejoined: list[object] = []
    for name, part in parts.items():
        stored = cast(dict[str, Any], part.payload)
        assert part.kind == "claim_register" and stored["quantity"] == name
        assert listed[name]["claims"] == len(stored["claims"])
        assert listed[name]["payload_sha256"] == part.as_record()["payload_sha256"]
        rejoined += stored["claims"]
    assert len(rejoined) == len(register.claims)


def test_family_tests_are_holm_adjusted_and_published() -> None:
    done, other, third = cell("waterfall"), cell("buffer"), cell("borrowed_buffer")
    first = Contrast(Factor.POLICY, done, other)
    second = Contrast(Factor.POLICY, done, third)
    missing = Contrast(Factor.POLICY, other, third)

    def record(contrast: Contrast, p: float) -> dict[str, object]:
        return {
            "key": contrast.key,
            "binary": [{"outcome": "failure", "p_value": p}, {"outcome": "x", "p_value": 0.0}],
        }

    sources = [
        ContrastSource(first, record(first, 0.01), None, 3),
        ContrastSource(second, record(second, 0.04), None, 3),
        ContrastSource(missing, None, "budget reached", 3),
    ]
    tests = family_tests(sources)
    assert [(t.contrast, t.p_value, t.test_method) for t in tests] == [
        (first.key, 0.01, EXACT_MCNEMAR),
        (second.key, 0.04, EXACT_MCNEMAR),
    ]
    assert [t.adjusted for t in tests] == pytest.approx([0.02, 0.04])
    adjusted = with_family_tests(sources, tests)
    assert [s.adjusted_p_value for s in adjusted] == pytest.approx([0.02, 0.04, None])
    group = DesignGroup(
        "demo", "Demo group", (done, other, third), contrasts=(first, second, missing)
    )
    summary = group_summary(group, [], adjusted, tests=tests).payload
    exact = summary["exact_tests"]
    assert isinstance(exact, dict) and exact["tested"] == 2 and exact["adjustment"] == "holm"
    register = build_register(
        contrasts=[replace(adjusted[0], quantity=Quantity.TAIL_LAW_SENSITIVITY)],
        reasons=other_reasons(Quantity.TAIL_LAW_SENSITIVITY),
    )
    (claim,) = register.claims
    assert claim.quantity == "tail_law_sensitivity" and claim.value is not None
    assert claim.value["p_value_holm"] == pytest.approx(0.02)


def test_a_p_value_that_underflows_is_stated_never_zero() -> None:
    p = float(stats.binom.cdf(6, 3337, 0.5))
    assert p == 0.0
    record = {
        "key": "k",
        "binary": [{"outcome": "failure", "p_value": 2.0 * p, "lower": 0.0}],
        "exact_tests": {"tests": [{"p_value": 0.0, "adjusted": 0.0}, {"adjusted": 0.0}]},
        "halves_p": 0.0,
        "seeds_adjusted": 0.0,
        "p_value_holm": 0.25,
    }
    stated = stated_p_values(record)
    assert isinstance(stated, dict)
    assert stated["binary"][0]["p_value"] == P_VALUE_UNDERFLOW
    assert stated["binary"][0]["lower"] == 0.0
    assert stated["exact_tests"]["tests"][0] == {
        "p_value": P_VALUE_UNDERFLOW,
        "adjusted": ADJUSTED_P_VALUE_UNDERFLOW,
    }
    assert stated["exact_tests"]["tests"][1] == {"adjusted": 0.0}
    assert stated["halves_p"] == P_VALUE_UNDERFLOW
    assert stated["seeds_adjusted"] == ADJUSTED_P_VALUE_UNDERFLOW
    assert stated["p_value_holm"] == 0.25
    assert f"below {math.ulp(0.0)!r}" in P_VALUE_UNDERFLOW
    assert "0.0" not in json.dumps(stated_p_values({"p_value": 0.0}))
    assert p_value_number(P_VALUE_UNDERFLOW) == 0.0
    assert p_value_number(0.5) == 0.5 and p_value_number("x") is None
    stored = contrast_envelope(record).payload
    assert _get_binary(stored)["p_value"] == P_VALUE_UNDERFLOW


def _get_binary(payload: object) -> dict[str, object]:
    assert isinstance(payload, dict)
    binary = payload["binary"]
    assert isinstance(binary, list) and isinstance(binary[0], dict)
    return binary[0]


def test_an_underflowing_p_value_enters_the_holm_family_and_is_stated() -> None:
    done, other, third = cell("waterfall"), cell("buffer"), cell("borrowed_buffer")
    first = Contrast(Factor.POLICY, done, other)
    second = Contrast(Factor.POLICY, done, third)
    stored = {
        "key": first.key,
        "binary": [{"outcome": "failure", "p_value": P_VALUE_UNDERFLOW}],
    }
    plain = {"key": second.key, "binary": [{"outcome": "failure", "p_value": 0.03}]}
    sources = [ContrastSource(first, stored, None, 2), ContrastSource(second, plain, None, 2)]
    tests = family_tests(sources)
    assert [t.p_value for t in tests] == [0.0, 0.03]
    assert [t.adjusted for t in tests] == pytest.approx([0.0, 0.03])
    group = DesignGroup("demo", "Demo group", (done, other, third), contrasts=(first, second))
    summary = group_summary(group, [], with_family_tests(sources, tests), tests=tests).payload
    exact = summary["exact_tests"]
    assert isinstance(exact, dict)
    assert exact["tests"][0]["p_value"] == P_VALUE_UNDERFLOW
    assert exact["tests"][0]["adjusted"] == ADJUSTED_P_VALUE_UNDERFLOW
    register = build_register(
        contrasts=[
            replace(s, quantity=Quantity.TAIL_LAW_SENSITIVITY)
            for s in with_family_tests(sources, tests)
        ],
        reasons=other_reasons(Quantity.TAIL_LAW_SENSITIVITY),
    )
    (part,) = register.part_envelopes().values()
    claims = part.payload["claims"]
    assert isinstance(claims, list)
    assert claims[0]["value"]["p_value_holm"] == ADJUSTED_P_VALUE_UNDERFLOW
    assert claims[1]["value"]["p_value_holm"] == pytest.approx(0.03)


def test_a_repeated_search_claim_states_its_repetition() -> None:
    target = ReverseTarget(
        REFERENCE_CONFIGURATION, LatticePoint(0.0, 0.05, 1.0, True, 1.0), 5.0, "waterfall", 5
    )
    record = {
        "target": target.key,
        "status": "computed",
        "outcome": "failure_found",
        "verification": {"status": "converged"},
        "candidate": {"severity": 0.1957},
    }
    repetition = {"repeated": True, "reason": "repeated with the full scan", "earlier": {}}
    source = SearchSource(
        target, None, f"{target.short_hash}-full-scan", record=record, repetition=repetition
    )
    register = build_register(searches=[source], reasons=other_reasons(Quantity.LEAST_SEVERE_SHOCK))
    (claim,) = register.claims
    assert claim.status == "reported" and claim.value is not None
    assert claim.value["repetition"] == repetition
    assert claim.value["candidate"] == {"severity": 0.1957}
    assert claim.artefact == f"reverse/{target.short_hash}-full-scan"


def test_calibration_spread_entries_of_the_stored_record() -> None:
    record = json.loads(DEPENDENCE.read_text(encoding="utf-8"))
    claims = stored_calibration_claims(record, "dependence/x")
    cases = 2 * 2 * 21
    losses = [c for c in claims if c.subject.startswith("calibration_spread|credit_loss|")]
    measured = [
        c
        for c in claims
        if c.subject.startswith("calibration_spread|dependence|") and c.status != NOT_COMPUTED
    ]
    absent = [c for c in claims if c.status == NOT_COMPUTED]
    assert len(losses) == cases * 2 * 2
    assert len(measured) == cases * 3 * 2
    assert len(absent) == cases and all(c.reason == DEPENDENCE_SPREAD_NOT_STORED for c in absent)
    first = losses[0].value
    assert first is not None and first["effective_sample_sizes"] is None
    assert first["effective_sample_size_status"] == ESS_NOT_STORED
    values = first["values"]
    assert isinstance(values, list) and len(values) == 10
    assert first["production"] == values[0]
    assert all("|period=10|move=0.0" in c.subject for c in measured)


def test_default_effect_calibration_and_exposure_entries() -> None:
    contrast = Contrast(Factor.POLICY, cell(), cell("buffer"))
    items = [{"quantity": "failure_difference", "values": [0.0, 0.1]}]
    claims = default_effect_calibration_claims(contrast, items, "calibration/default_effect")
    assert claims[0].subject == f"calibration_spread|{contrast.key}|failure_difference"
    assert claims[0].value == items[0]
    profile = {
        "netting_set": "aggregate",
        "measure": "close_out",
        "margin_period": 10,
        "move": 0.0,
        "n_paths": 4,
        "expected": [0.0, 1.0, 3.0, 2.0],
        "epe": 2.0,
        "effective_epe": 2.5,
        "positive_share": [0.0, 0.5, 1.0, 0.75],
        "potential_future_exposure": [
            {
                "level": 0.95,
                "value": [0.0, 2.0, 5.0, 4.0],
                "lower": [0.0, 1.0, 4.0, 3.0],
                "upper": [0.0, 3.0, 6.0, 5.0],
                "coverage": 0.96,
                "precision_target": 0.1,
                "days_target_not_met": 3,
            }
        ],
    }
    (entry,) = exposure_claims({"profiles": [profile]}, "exposure/x")
    assert entry.subject == "exposure|netting_set=aggregate|measure=close_out|period=10|move=0.0"
    assert entry.value is not None
    assert entry.value["peak_expected"] == 3.0
    assert entry.value["positive_share_minimum"] == 0.5
    assert entry.value["positive_share_maximum"] == 1.0
    pfe = entry.value["potential_future_exposure"]
    assert isinstance(pfe, list)
    assert pfe[0] == {
        "level": 0.95,
        "peak": 5.0,
        "peak_day": 2,
        "peak_lower": 4.0,
        "peak_upper": 6.0,
        "coverage": 0.96,
        "precision_target": 0.1,
        "days": 3,
        "days_target_not_met": 3,
    }


def test_dependence_and_credit_loss_claims_from_the_stored_record() -> None:
    record = json.loads(DEPENDENCE.read_text(encoding="utf-8"))
    claims = dependence_claims(record, "dependence/dependence-eef8544a0bf7623f")
    assert len(claims) == 2 * 2 * 21 * (2 * 3 * 3 * 3)
    losses = credit_loss_claims(record, "dependence/dependence-eef8544a0bf7623f")
    assert len(losses) == 2 * 2 * 21 * 2 * 2
    first = losses[0].value
    assert first is not None
    relative = first["relative_standard_error"]
    assert isinstance(relative, float)
    assert first["target_met"] == (relative <= 0.02)
    register = build_register(
        records={Quantity.DEPENDENCE: claims, Quantity.EXPECTED_CREDIT_LOSS: losses},
        reasons=other_reasons(Quantity.DEPENDENCE, Quantity.EXPECTED_CREDIT_LOSS),
    )
    assert register.coverage()["dependence"][REPORTED] == len(claims)


def test_record_claims_keep_their_status() -> None:
    entry = RecordClaim("exposure|x", "exposure/x", None, NOT_COMPUTED, "no exposure record")
    register = build_register(
        records={Quantity.EXPOSURE: [entry]}, reasons=other_reasons(Quantity.EXPOSURE)
    )
    assert register.claims[0].status == NOT_COMPUTED


# Convergence and calibration spread ----------------------------------------------------------


def test_convergence_hand_cases() -> None:
    same = HeadlineEstimate(0.01, 0.001, 150)
    shifted = HeadlineEstimate(0.02, 0.001, 300)
    zero = HeadlineEstimate(0.0, 0.0, 0)
    few = HeadlineEstimate(0.001, 0.0005, 20)
    items = [
        ConvergenceItem("c1", "failure_incidence", (same, same), (same, same, same), 450),
        ConvergenceItem("c2", "failure_incidence", (same, shifted), (same, same, same), 450),
        ConvergenceItem("c3", "failure_incidence", (zero, zero), (zero, zero, zero), 0),
        ConvergenceItem("c4", "failure_incidence", (few, few), (few, few, few), 60),
    ]
    records = {r.cell: r for r in convergence(items)}
    assert records["c1"].passed is True and records["c1"].halves_p == pytest.approx(1.0)
    assert records["c2"].passed is False
    expected = math.erfc(0.01 / math.sqrt(2e-6) / math.sqrt(2.0))
    assert records["c2"].halves_p == pytest.approx(expected)
    assert records["c2"].halves_adjusted == pytest.approx(min(1.0, 2 * expected))
    assert records["c3"].tested is False and records["c3"].statement.startswith("no event")
    assert records["c4"].eligible is False and records["c4"].passed is None
    assert records["c4"].statement.startswith("no claim: 60 events, fewer than 100")
    with pytest.raises(ClaimError):
        convergence([items[0], items[0]])


def test_headline_estimates_and_seed_block_items() -> None:
    principal = build(1000, failures=120)
    estimates = headline_estimates(principal)
    incidence = estimates["failure_incidence"]
    assert incidence.estimate == pytest.approx(0.12)
    assert incidence.standard_error == pytest.approx(math.sqrt(0.12 * 0.88 / 1000))
    assert incidence.events == 120 and incidence.numerical_events == 0
    rmst = estimates["restricted_mean_survival"]
    assert rmst.estimate == pytest.approx((120 * 10 + 880 * 30) / 1000)
    assert rmst.events == 120
    q05 = estimates["min_headroom_q05"]
    # ranks 1..120 hold -0.5; the 50th value is the 5% quantile of 1,000 paths
    assert q05.estimate == -0.5 and q05.events is None
    blocks = [build(4000, 160), build(2000, 80, 4000), build(2000, 80, 6000)]
    items = items_for(cell(), blocks)
    assert [i.quantity for i in items] == [
        "failure_incidence",
        "restricted_mean_survival",
        "min_headroom_q05",
    ]
    first = items[0]
    assert first.events == 320 and first.numerical_events == 0
    assert first.halves[0].estimate == pytest.approx(160 / 2000)
    assert first.halves[1].estimate == 0.0
    assert [b.estimate for b in first.blocks] == pytest.approx([0.04, 0.04, 0.04])
    with pytest.raises(ClaimError):
        items_for(cell(), blocks[:2])
    weighted = build(10, failures=2)
    weighted["default_weight"] = [0.5] * 5 + [0.25] * 5
    assert headline_estimates(weighted)["failure_incidence"].estimate == pytest.approx(1.0 / 3.75)


def test_paired_headline_and_items() -> None:
    base, other = build(100, 3), build(100, 7)
    difference = paired_headline(base, other)
    d = np.zeros(100)
    d[3:7] = 1.0
    assert difference.estimate == pytest.approx(0.04)
    assert difference.standard_error == pytest.approx(float(d.std()) / 10.0)
    assert difference.events == 4
    blocks_b = [build(40, 2), build(20, 1, 40), build(20, 1, 60)]
    blocks_o = [build(40, 4), build(20, 2, 40), build(20, 2, 60)]
    item = paired_items_for(cell("waterfall"), cell("buffer"), blocks_b, blocks_o)
    assert item.quantity == "incidence_difference" and item.events == 2 + 1 + 1
    with pytest.raises(ClaimError):
        paired_headline(base, build(100, 3, 1))


def test_calibration_spread_by_reweighting() -> None:
    summary = build(4, failures=1)
    summary["min_headroom"] = [-0.5, 1.0, 2.0, 3.0]
    other = build(4, failures=2)
    weights = {0: np.ones(4), 1: np.array([3.0, 1.0, 1.0, 1.0]), 2: np.array([0.0, 1.0, 1.0, 2.0])}
    spread = {q.quantity: q for q in calibration_reweighting(summary, weights, other=other)}
    incidence = spread["failure_incidence"]
    assert incidence.values == pytest.approx((0.25, 0.5, 0.0))
    assert incidence.effective_sample_sizes == pytest.approx((4.0, 36.0 / 12.0, 16.0 / 6.0))
    assert incidence.production == pytest.approx(0.25)
    assert incidence.standard_deviation == pytest.approx(0.25)
    assert spread["restricted_mean_survival"].values[1] == pytest.approx((3 * 10 + 90) / 6)
    assert spread["min_headroom_q05"].values == pytest.approx((-0.5, -0.5, 1.0))
    assert spread["incidence_difference"].values == pytest.approx((0.25, 1.0 / 6.0, 0.25))
    with pytest.raises(ClaimError):
        calibration_reweighting(summary, {1: np.ones(4)})
    claims = calibration_claims(cell(), None, "calibration/x")
    assert len(claims) == 4 and all(c.status == NOT_APPLICABLE for c in claims)
    assert claims[0].reason == NO_DEFAULT_CALIBRATION_REASON
    entry = Claim("calibration_spread", "x", "a", NOT_APPLICABLE, None, claims[0].reason)
    assert entry.value is None
    with pytest.raises(ClaimError):
        Claim("calibration_spread", "x", "a", NOT_APPLICABLE, None, None)


# Restatement ---------------------------------------------------------------------------------


def test_resilience_restatement() -> None:
    flat = build(1)
    flat["path_id"] = -1
    flat["status"][0] = 1
    flat["failure_day"][0] = 5
    flat["failure_class"][0] = 1
    flat["failure_counterparty"][0] = 1
    flat["failure_position"][0] = 9
    flat["unmet_amount"][0] = 1.01
    point = LatticePoint(0.0, 0.05, 0.0, True, 1.0)
    lattice_cell = Cell(REFERENCE_CONFIGURATION, point, 5.0, "waterfall", shock=MarketShock.flat())
    regime_cell = Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("severe"),
        5.0,
        "waterfall",
        shock=MarketShock.flat(),
    )
    outcome = scenario_outcome(flat)
    record = resilience_restatement(
        [
            (cell("waterfall"), build(100, 0), None),
            (cell("buffer"), build(100, 100), None),
            (cell("no_sales"), None, "budget reached"),
        ],
        [(lattice_cell, outcome), (regime_cell, outcome)],
    )
    assert record["cells_with_no_failure_observed"] == 1
    assert record["cells_where_every_path_fails"] == 1
    rows = record["flat_lattice"]
    assert isinstance(rows, list) and len(rows) == 1
    assert rows[0]["points_failing"] == 1
    regime_rows = record["flat_regime_outcomes"]
    assert isinstance(regime_rows, list) and len(regime_rows) == 1
    with pytest.raises(ClaimError):
        resilience_restatement([(cell(), None, None)])


# Study design and the register ---------------------------------------------------------------


def test_design_declares_22_computed_and_32_resilience_cells_not_computed() -> None:
    assert len(RESILIENCE_GRID) == 54
    assert len(RESILIENCE_COMPUTED) == 22 and set(RESILIENCE_GRID) >= RESILIENCE_COMPUTED
    claims = design_claims()
    resilience = {c.subject for c in claims if c.subject.startswith("resilience|")}
    assert len(resilience) == 32
    assert sum(c.subject.startswith("resilience|") for c in claims) == 32 * len(CELL_QUANTITIES)
    families = [c for c in claims if c.subject.startswith("reverse-family|")]
    computed = [f for f in SEARCH_FAMILIES if search_family_computed(*f)]
    # lattice-wide: 2; named 5-day: 6 x 4; named 1-day: 2 x 3; rolling horizon: 2
    assert len(computed) == 2 + 24 + 6 + 2
    whole = [c for c in families if "|standby=" not in c.subject]
    assert len(whole) == len(SEARCH_FAMILIES) - len(computed) == 120 - 34
    standby = sorted(c.subject for c in families if "|standby=" in c.subject)
    assert standby == [
        "reverse-family|cfg=lev14-cash10|policy=rolling_horizon|ramp=5|scope=named|standby=0.0",
        "reverse-family|cfg=lev64-cash10|policy=rolling_horizon|ramp=5|scope=named|standby=0.0",
    ]
    assert all("standby limit 0" in str(c.reason) for c in families if c.subject in standby)
    assert all(c.status == NOT_COMPUTED and c.by_design and c.reason for c in claims)
    assert search_family_computed(REFERENCE_CONFIGURATION, "buffer", 5, "lattice")
    assert not search_family_computed("lev64-cash10", "buffer", 5, "lattice")
    assert not search_family_computed("lev24-cash10", "rolling_horizon", 5, "named")
    assert not search_family_computed("lev24-cash10", "waterfall", 1, "named")
    assert search_family_computed("lev64-cash10", "borrowed_buffer", 1, "named")
    assert not search_family_computed(REFERENCE_CONFIGURATION, "no_sales", 1, "named")


def test_check_design_refuses_a_cell_or_search_outside_it() -> None:
    inside = Cell(
        "lev24-cash10",
        FundingRegimeRef("severe"),
        5.0,
        "buffer",
        covariance="rate_stressed",
        law="student_t",
    )
    check_design([inside, cell()])
    with pytest.raises(ClaimError, match="outside the computed resilience"):
        check_design([inside.but(covariance="full")])
    named = target().funding
    check_design([], [ReverseTarget(REFERENCE_CONFIGURATION, named, 5.0, "waterfall", 1)], [named])
    with pytest.raises(ClaimError, match="outside the searched families"):
        check_design([], [ReverseTarget("lev24-cash10", named, 5.0, "waterfall", 1)], [named])
    with pytest.raises(ClaimError, match="outside the searched families"):
        check_design([], [ReverseTarget("lev24-cash10", named, 5.0, "waterfall", 5)], [])


def test_register_with_design_claims_and_refusal_of_an_unexplained_gap() -> None:
    by_design = design_claims()
    reasons = other_reasons(Quantity.LEAST_SEVERE_SHOCK, *CELL_QUANTITIES)
    register = build_register(by_design=by_design, reasons=reasons)
    coverage = register.coverage()
    assert coverage["failure_incidence"][BY_DESIGN] == 32
    assert coverage["least_severe_shock"][BY_DESIGN] == 86 + 2
    record = register.as_record()
    assert record["coverage"] == coverage
    # a declared resilience cell with neither a stored result nor a reason is refused
    with pytest.raises(ClaimError, match="no stored result or documented reason"):
        build_register(cells=[CellSource(cell(), None)], by_design=by_design, reasons=reasons)
    # a claim not marked as by design cannot be passed as one
    plain = Claim("failure_incidence", "x", "a", NOT_COMPUTED, None, "budget")
    with pytest.raises(ClaimError):
        build_register(by_design=[plain], reasons=other_reasons())
    with pytest.raises(ClaimError):
        Claim("failure_incidence", "x", "a", REPORTED, {"v": 1}, by_design=True)


def _search_record(
    key: str, *, status: str = "computed", verification: str = "converged"
) -> dict[str, object]:
    return {
        "target": key,
        "status": status,
        "reason": "" if status == "computed" else "not computed within the declared budget",
        "outcome": "failure_found" if status == "computed" else None,
        "statement": "failure found within the searched ball",
        "least_severe_statement": verification == "converged",
        "domain": {"radius": 8.0},
        "resolution": {"radial": 0.01, "angular": 0.39, "overstatement_bound": 0.2},
        "candidate": {"severity": 2.5},
        "verification": {"status": verification},
    }


def test_search_records_pass_through_unchanged() -> None:
    first = target()
    second = ReverseTarget(REFERENCE_CONFIGURATION, first.funding, 5.0, "buffer", 1)
    third = ReverseTarget(REFERENCE_CONFIGURATION, first.funding, 5.0, "no_sales", 5)
    stored = _search_record(first.key)
    sources = [
        SearchSource(first, None, first.short_hash, record=stored),
        SearchSource(
            second,
            None,
            second.short_hash,
            record=_search_record(second.key, verification="unconverged"),
        ),
        SearchSource(
            third, None, third.short_hash, record=_search_record(third.key, status="not_computed")
        ),
    ]
    register = build_register(searches=sources, reasons=other_reasons(Quantity.LEAST_SEVERE_SHOCK))
    claims = {c.subject: c for c in register.claims}
    assert claims[first.key].status == REPORTED and claims[first.key].value == stored
    assert claims[second.key].status == UNCONVERGED
    assert claims[third.key].status == NOT_COMPUTED
    wrong = SearchSource(first, None, first.short_hash, record=_search_record(second.key))
    with pytest.raises(ClaimError, match="another search"):
        build_register(searches=[wrong], reasons=other_reasons(Quantity.LEAST_SEVERE_SHOCK))


def test_sizing_claims_replace_or_withdraw_each_figure() -> None:
    figures = sizing_figure_grid()
    assert len(figures) == 2 * 3 * 3 * 4
    computed = Cell(
        REFERENCE_CONFIGURATION,
        FundingRegimeRef("tightened"),
        5.0,
        "waterfall",
        covariance="rate_stressed",
        law="student_t",
    )
    gaussian = computed.but(law="gaussian", policy="buffer")
    engine = build(10, failures=2)
    comparison = sizing_comparison(engine, _sizing(engine, [0, 1, 2]))
    assert (comparison.both, comparison.sizing_only) == (2, 1)
    claims = sizing_claims(
        [(computed, comparison)],
        figures,
        "sizing/x",
        engine={gaussian.key: failure_incidence(build(10, failures=1))},
    )
    by_status: dict[str, int] = {}
    for claim in claims:
        by_status[claim.status] = by_status.get(claim.status, 0) + 1
    # one comparison claim, two replaced figures, the rest withdrawn by design
    assert by_status == {REPORTED: 3, NOT_COMPUTED: len(figures) - 2}
    replaced = [c for c in claims if c.value is not None and c.value.get("status") == "replaced"]
    assert {c.value["cell"] for c in replaced if c.value} == {computed.key, gaussian.key}
    withdrawn = [c for c in claims if c.status == NOT_COMPUTED]
    assert all(c.by_design and c.reason and "withdrawn" in c.reason for c in withdrawn)
    register = build_register(
        records={Quantity.SIZING_COMPARISON: claims},
        reasons=other_reasons(Quantity.SIZING_COMPARISON),
    )
    assert register.coverage()["sizing_comparison"][BY_DESIGN] == len(figures) - 2


def _sizing(engine: SummaryArray, failing: list[int]) -> PathOutcomes:
    """Sizing outcomes carrying only the fields the comparison reads."""
    failed = np.zeros(engine.shape[0], dtype=np.bool_)
    failed[failing] = True
    return cast(
        PathOutcomes,
        SimpleNamespace(
            path_ids=np.asarray(engine["path_id"]),
            failed=failed,
            failure_day=np.where(failed, 10, 0),
        ),
    )


def test_targeted_contrast_record_in_the_register(tmp_path: Path) -> None:
    base_cell, other_cell = cell("waterfall"), cell("rolling_horizon")
    reference = build(20, failures=2)
    other = build(20, failures=3)
    ids = [0, 1, 2, 5, 9]
    sample = targeted_sample(
        ids,
        ["certainty", "certainty", "rest", "rest", "rest"],
        [1.0, 1.0, 3 / 18, 3 / 18, 3 / 18],
        {"certainty": 2, "rest": 18},
        remainder="rest",
    )
    result = targeted_compare(
        base_cell, other_cell, sample, reference, other, opening_nav=100.0, resamples=50
    )
    contrast = Contrast(Factor.POLICY, base_cell, other_cell)
    register = build_register(
        contrasts=[ContrastSource(contrast, result.as_record())],
        reasons=other_reasons(Quantity.POLICY_DIFFERENCE),
    )
    claim = register.claims[0]
    assert claim.status == REPORTED and claim.value is not None
    assert claim.value["sampling"] == "targeted"
    assert claim.value["disclosure"] is not None
    binary = claim.value["binary"]
    assert isinstance(binary, list) and binary[0]["outcome"] == "failure"
    # path 2 changes in the stratum drawn at random, weight 18 / 3: change 6 / 20
    assert binary[0]["change"] == pytest.approx(6 / 20)
    assert binary[0]["escalation"] is False and binary[0]["remainder_bound"] is None
    assert binary[0]["remainder_changes"] == 1 and binary[0]["escalation_rule"] is False
    assert binary[0]["test_method"] == "exact_sign_flip_design_weighted"
    wrong = Contrast(Factor.POLICY, base_cell, cell("buffer"))
    with pytest.raises(ClaimError, match="another contrast"):
        build_register(
            contrasts=[ContrastSource(wrong, result.as_record())],
            reasons=other_reasons(Quantity.POLICY_DIFFERENCE),
        )


# Paths a paired contrast is on ---------------------------------------------------------------


def _paired_value(
    contrast: Contrast, record: dict[str, object], cells: tuple[CellSource, ...] = ()
) -> dict[str, Any]:
    """The register value of a paired contrast, the register also holding ``cells``."""
    quantity = FACTOR_QUANTITY[contrast.factor]
    register = build_register(
        cells=cells,
        contrasts=[ContrastSource(contrast, record)],
        reasons=other_reasons(quantity, *(CELL_QUANTITIES if cells else ())),
    )
    (claim,) = (c for c in register.claims if c.quantity == str(quantity))
    assert claim.status == REPORTED and claim.value is not None
    return dict(claim.value)


def test_a_paired_contrast_on_every_path_of_both_cells_says_every_path() -> None:
    contrast = Contrast(Factor.POLICY, cell("waterfall"), cell("buffer"))
    base, other = build(40, failures=3), build(40, failures=1)
    record = compare(contrast, base, other, opening_nav=100.0, resamples=50).as_record()
    value = _paired_value(contrast, record)
    assert value["sampling"] == EVERY_PATH == "every path" and value["n_paths"] == 40
    assert not {"note", "sample", "base_paths", "other_paths"} & set(value)
    # a record that does not state the paths its cells hold is not said to be on every path
    unstated = {k: v for k, v in record.items() if k not in ("base_paths", "other_paths")}
    assert _paired_value(contrast, unstated)["sampling"] is None


def test_a_paired_contrast_on_the_first_paths_of_a_larger_cell_states_both_counts() -> None:
    contrast = Contrast(Factor.POLICY, cell("waterfall"), cell("buffer"))
    base, other = build(60, failures=3), build(40, failures=1)
    record = compare(contrast, base, other, opening_nav=100.0, resamples=50).as_record()
    value = _paired_value(contrast, record)
    assert value["sampling"] == FIRST_PATHS == "first paths of each cell"
    assert (value["n_paths"], value["base_paths"], value["other_paths"]) == (40, 60, 40)
    assert value["note"] == FIRST_PATHS_NOTE and "sample" not in value
    stored = cast(list[dict[str, Any]], record["binary"])
    assert value["binary"][0]["difference"] == stored[0]["difference"] == pytest.approx(-0.05)


def test_a_cell_holding_more_paths_than_the_record_states_is_not_on_every_path() -> None:
    base_cell, other_cell = cell("waterfall"), cell("buffer")
    contrast = Contrast(Factor.POLICY, base_cell, other_cell)
    base, other = build(60, failures=3), build(40, failures=1)
    # the record of arms cut to equal length before the comparison states 40 paths of each
    record = compare(contrast, base[:40], other, opening_nav=100.0, resamples=50).as_record()
    assert record["base_paths"] == record["other_paths"] == record["n_paths"] == 40
    assert _paired_value(contrast, record)["sampling"] == EVERY_PATH
    cells = (
        CellSource(base_cell, cell_aggregate(base_cell, base, opening_nav=100.0)),
        CellSource(other_cell, cell_aggregate(other_cell, other, opening_nav=100.0)),
    )
    value = _paired_value(contrast, record, cells)
    assert value["sampling"] == FIRST_PATHS and value["note"] == FIRST_PATHS_NOTE
    assert (value["n_paths"], value["base_paths"], value["other_paths"]) == (40, 60, 40)
    whole = (
        CellSource(base_cell, cell_aggregate(base_cell, base[:40], opening_nav=100.0)),
        cells[1],
    )
    assert _paired_value(contrast, record, whole)["sampling"] == EVERY_PATH


def test_another_cell_holding_more_paths_than_the_record_states_is_not_on_every_path() -> None:
    base_cell, other_cell = cell("waterfall"), cell("buffer")
    contrast = Contrast(Factor.POLICY, base_cell, other_cell)
    base, other = build(40, failures=3), build(60, failures=1)
    record = compare(contrast, base, other[:40], opening_nav=100.0, resamples=50).as_record()
    assert record["base_paths"] == record["other_paths"] == record["n_paths"] == 40
    cells = (
        CellSource(base_cell, cell_aggregate(base_cell, base, opening_nav=100.0)),
        CellSource(other_cell, cell_aggregate(other_cell, other, opening_nav=100.0)),
    )
    value = _paired_value(contrast, record, cells)
    assert value["sampling"] == FIRST_PATHS and value["note"] == FIRST_PATHS_NOTE
    assert (value["n_paths"], value["base_paths"], value["other_paths"]) == (40, 40, 60)


def test_a_paired_contrast_on_a_subsample_carries_its_sample_and_note() -> None:
    base_cell = cell("rolling_horizon")
    level = Sensitivity(SensitivityName.FUNDING_FORECAST, "no_rollover")
    contrast = Contrast(Factor.SENSITIVITY, base_cell, base_cell.but(sensitivity=level))
    ids = [0, 3, 4, 8]
    design = targeted_sample(ids, ["certainty"] * 4, [0.4] * 4, {"certainty": 10})
    base = sampled_rows(build(20, failures=4), design)
    other = sampled_rows(build(20, failures=1), design)
    record = compare(contrast, base, other, opening_nav=100.0, resamples=50).as_record()
    assert record["base_paths"] == record["other_paths"] == record["n_paths"] == 4
    sample = {"plan": "random.forecast", "design": design.as_record()}
    note = "paired on the paths drawn from the certainty stratum: not the whole cell"
    value = _paired_value(contrast, {**record, "sample": sample, "note": note})
    assert value["sampling"] == "subsample of the certainty stratum"
    assert value["sample"] == sample and value["note"] == note and value["n_paths"] == 4
    assert value["sample"]["design"]["strata"][0]["inclusion_probability"] == 0.4
    stored = cast(list[dict[str, Any]], record["binary"])
    # of the four paths only path 3 fails in the base arm alone: the change is -1 / 4
    assert value["binary"][0]["difference"] == stored[0]["difference"] == pytest.approx(-0.25)
    assert value["factor"] == "sensitivity" and value["disclosure"] is not None
    several = {**sample, "design": {"strata": [{"name": "certainty"}, {"name": "random"}]}}
    value = _paired_value(contrast, {**record, "sample": several, "note": note})
    assert value["sampling"] == "subsample" and value["sample"] == several
