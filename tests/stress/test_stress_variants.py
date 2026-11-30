"""Contract-term variants: each differs from the reference in exactly its one term, opens
feasibly, and reaches the engine.

Hand cases on the flat market of the reference fund, reference setting, overnight rate
``r``, interest of days 1-4 (8 calendar days with day 5) on the overnight principal:

* repo tenor all overnight (40.00 overnight), complete withdrawal of overnight funding,
  standby 5: 40 plus interest due on day 5 against 10 less interest and 5 of standby:
  ``25 + 40 (r + 0.10%) 8 / 360`` unmet; severe funding (rollover 0.25, 30.00 due):
  ``15 + 40 (r + 0.10%) 8 / 360``;
* repo tenor all term: no overnight tranche, so complete withdrawal causes no failure;
* renewal notice 0 days under severe funding: a waterfall that sells on the notice cannot
  settle before the maturity and fails on day 10; with the reference 2 days it survives.
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))

import math

import pytest
from stress_testing import ROOT, reference_parameters

from marginbound.config.schema import Commitment, Custody, FundConfig, ReceivedCashUse
from marginbound.simulation.obligations import ObligationKind
from marginbound.simulation.records import PathStatus
from marginbound.stress.cells import (
    REFERENCE_CONFIGURATION,
    Cell,
    ContractTerm,
    LatticePoint,
    MarketShock,
    TermVariant,
    term_variants,
)
from marginbound.stress.scenarios import StudyResolver, run_deterministic
from marginbound.stress.summary import NUMERICAL_UNMET_AMOUNT, STATUS_CODES, obligation_class_of
from marginbound.stress.variants import (
    STANDBY_FIELDS,
    TERM_FIELDS,
    VariantError,
    apply_term,
    changed_fields,
    contract_term_reports,
    standby_variant,
    within_term,
)

TOLERANCE = 1e-9
FAILURE = STATUS_CODES[PathStatus.LIQUIDITY_FAILURE]
VALID = STATUS_CODES[PathStatus.VALID]


@cache
def resolver() -> StudyResolver:
    return StudyResolver.from_root(ROOT, (REFERENCE_CONFIGURATION, "lev44-cash10"))


def reference() -> FundConfig:
    return resolver().base_configuration(REFERENCE_CONFIGURATION)


@pytest.mark.parametrize("variant", term_variants(), ids=lambda v: v.key)
def test_each_variant_changes_exactly_its_term(variant: TermVariant) -> None:
    built = apply_term(reference(), variant)
    changed = changed_fields(reference(), built)
    assert changed
    assert variant.term is not None
    assert within_term(changed, TERM_FIELDS[variant.term])
    for other, patterns in TERM_FIELDS.items():
        if other is not variant.term:
            assert not any(within_term((path,), patterns) for path in changed)


def test_variant_values() -> None:
    config = reference()
    notice = apply_term(config, TermVariant(ContractTerm.RENEWAL_NOTICE, "0"))
    assert notice.repo.term_renewal_notice_days == 0
    restricted = apply_term(config, TermVariant(ContractTerm.RECEIVED_MARGIN_USE, "restricted"))
    assert {a.variation_margin.received_cash_use for a in restricted.agreements} == {
        ReceivedCashUse.RESTRICTED
    }
    netting = apply_term(config, TermVariant(ContractTerm.SAME_CUTOFF_NETTING, "on"))
    assert netting.margin_settlement.same_cutoff_netting
    custody = apply_term(
        config, TermVariant(ContractTerm.INDEPENDENT_AMOUNT_CUSTODY, "held_by_dealer")
    )
    assert {a.independent_amount.custody for a in custody.agreements} == {Custody.HELD_BY_DEALER}
    grace = apply_term(config, TermVariant(ContractTerm.GRACE_PERIOD, "1"))
    assert {a.termination.grace_period_days for a in grace.agreements} == {1}
    unwind = apply_term(config, TermVariant(ContractTerm.PLEDGED_UNWIND, "not_allowed"))
    assert not unwind.repo.dvp_unwind_allowed
    nav = apply_term(config, TermVariant(ContractTerm.NAV_DECLINE_TERMINATION, "on"))
    assert all(a.termination.nav_decline_enabled for a in nav.agreements)
    assert apply_term(config, TermVariant()) is config


@pytest.mark.parametrize("identifier", [REFERENCE_CONFIGURATION, "lev44-cash10"])
def test_repo_tenor_keeps_the_principal(identifier: str) -> None:
    config = resolver().base_configuration(identifier)
    total = math.fsum(t.principal for t in config.repo.tranches)
    overnight = apply_term(config, TermVariant(ContractTerm.REPO_TENOR, "all_overnight"))
    (single,) = overnight.repo.tranches
    assert single.commitment is Commitment.UNCOMMITTED
    assert single.principal == pytest.approx(total, abs=TOLERANCE)
    term = apply_term(config, TermVariant(ContractTerm.REPO_TENOR, "all_term"))
    committed = [t for t in config.repo.tranches if t.commitment is Commitment.COMMITTED]
    assert [t.tranche_id for t in term.repo.tranches] == [t.tranche_id for t in committed]
    assert all(t.principal == pytest.approx(total / len(committed)) for t in term.repo.tranches)
    reports = contract_term_reports(config, reference_parameters())
    assert all(report.feasible for report in reports), [r.reason for r in reports]


def test_tenor_refuses_accrued_interest() -> None:
    data = reference().model_dump(mode="json")
    data["repo"]["tranches"][1]["opening_accrued_interest"] = 0.01
    accrued = FundConfig.model_validate(data)
    with pytest.raises(VariantError):
        apply_term(accrued, TermVariant(ContractTerm.REPO_TENOR, "all_overnight"))


def test_every_variant_and_standby_level_opens_feasibly() -> None:
    reports = contract_term_reports(reference(), reference_parameters())
    assert [r.key for r in reports] == [
        "reference",
        *(v.key for v in term_variants()),
        "standby_limit:0.0",
        "standby_limit:10.0",
    ]
    for report in reports:
        assert report.feasible and report.within_term and not report.reason, report.key
    assert reports[0].changed == ()
    for limit in (0.0, 10.0):
        built = standby_variant(reference(), limit)
        assert changed_fields(reference(), built) == STANDBY_FIELDS
        assert built.standby.limit == limit
    with pytest.raises(VariantError):
        standby_variant(reference(), -1.0)


def _flat(point: str, policy: str, variant: TermVariant) -> Cell:
    return Cell(
        REFERENCE_CONFIGURATION,
        LatticePoint.named(resolver().lattice, point),
        5.0,
        policy,
        shock=MarketShock.flat(),
        terms=variant,
    )


def test_resolver_applies_the_variant() -> None:
    variant = TermVariant(ContractTerm.SAME_CUTOFF_NETTING, "on")
    cell = _flat("normal", "waterfall", variant)
    assert resolver().configuration(cell) == apply_term(reference(), variant)
    notice = _flat("severe", "waterfall", TermVariant(ContractTerm.RENEWAL_NOTICE, "1"))
    configuration = resolver().configuration(notice)
    assert resolver().conditions(notice, configuration).renewal_notice_days == 1


@pytest.mark.parametrize(("point", "due"), [("complete_withdrawal", 40.0), ("severe", 30.0)])
def test_all_overnight_tenor_flat_path(point: str, due: float) -> None:
    rate = reference_parameters().as_of.overnight.r_on
    cell = _flat(point, "no_sales", TermVariant(ContractTerm.REPO_TENOR, "all_overnight"))
    summary = run_deterministic(resolver(), cell).summary
    assert (summary.status, summary.failure_day) == (FAILURE, 5)
    expected = due - 15.0 + 40.0 * (rate + 0.001) * 8 / 360
    assert summary.unmet_amount == pytest.approx(expected, abs=TOLERANCE)


def test_all_term_tenor_survives_complete_withdrawal() -> None:
    cell = _flat(
        "complete_withdrawal", "no_sales", TermVariant(ContractTerm.REPO_TENOR, "all_term")
    )
    assert run_deterministic(resolver(), cell).summary.status == VALID


def test_renewal_notice_of_zero_days_fails_the_waterfall() -> None:
    reference_run = run_deterministic(resolver(), _flat("severe", "waterfall", TermVariant()))
    assert reference_run.summary.status == VALID
    notice = TermVariant(ContractTerm.RENEWAL_NOTICE, "0")
    summary = run_deterministic(resolver(), _flat("severe", "waterfall", notice)).summary
    assert (summary.status, summary.failure_day) == (FAILURE, 10)
    assert obligation_class_of(summary.failure_class) is ObligationKind.TERM_REPO
    assert summary.unmet_amount > NUMERICAL_UNMET_AMOUNT
