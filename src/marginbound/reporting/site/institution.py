"""Datasets of the fund's opening position, its funding contracts and its collateral.

Three datasets are built here:

* ``institution``: the opening balance sheet, inventory by location and encumbrance, the
  contractual position and the resilience indicators of every configuration of the study;
* ``funding``: the funding and margin terms, the funding regimes, the day-by-day ledger of
  the reference fund on the flat market under every funding regime and policy that has a
  published flat-market record, and the published drivers of failure;
* ``collateral``: eligibility, haircuts and haircut-adjusted lending value of every asset,
  the pledges at opening, what each policy does with collateral and sales, and the published
  comparison of the policies.

Sources. The opening state is the opening report of the committed configuration
(``marginbound.config.opening.opening_report``): arithmetic on the configuration, which
never alters it. Its figures cite the configuration file and the report field, prefixed
``opening:``. A contract term cites the configuration file and its JSON path. A result cites
the published record and the JSON path of the value. Every figure is read with ``_read`` or
``_estimate`` from the parsed file at that path, so the cited field is the field read.

Replays. The flat-market ledger is not stored. It is obtained by running the engine again on
the published flat-market case (the case's own cell key, resolved by the study's resolver)
and is exported only when the replay's outcome equals the published record exactly: status,
failure day, obligation class, position and counterparty, unmet amount, NAV at failure,
smallest headroom and, on a surviving case, terminal free cash gross and net. Its figures
cite the replayed record's file and the field ``replay``; a case whose replay differs is
exported without a ledger and listed in ``replay_mismatches``.

Display text. Every key carries a ``label`` in plain financial language; internal
identifiers stay in fields named ``key``. Amounts are USD millions; shares, rates and
haircuts are fractions; a difference of two shares has unit ``pp`` and is also a fraction.
"""

from __future__ import annotations

import datetime as dt
import functools
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from marginbound.config.opening import OpeningReport, opening_report, treasury_valuation_percentage
from marginbound.config.schema import FundConfig, load_fund_config
from marginbound.config.timegrid import grid_from_settings
from marginbound.institution.opening import open_institution
from marginbound.reporting.site import Dataset, SiteContext, SiteError, figure
from marginbound.simulation.obligations import ObligationKind
from marginbound.simulation.records import FailureRecord, PathRecord
from marginbound.simulation.standard import run_standard
from marginbound.stress.cells import Cell
from marginbound.stress.runner import PATH_OPTIONS, resolve_cell
from marginbound.stress.scenarios import StudyResolver
from marginbound.stress.summary import summarise

HEADLINE: Final = "data/study/headline/headline.json"
REGISTER: Final = "data/study/claim_register"
FLAT_RECORD: Final = f"{REGISTER}/flat_path_outcome.json"
FAILURE_RECORD: Final = f"{REGISTER}/failure_incidence.json"
SOLVENCY_RECORD: Final = f"{REGISTER}/solvency_at_failure.json"
SHORTFALL_RECORD: Final = f"{REGISTER}/shortfall.json"
DIFFERENCE_RECORD: Final = f"{REGISTER}/policy_difference.json"
REGIME_FILE: Final = "config/regimes.json"
REFERENCE: Final = "lev14-cash10"
"""Key of the reference fund."""
REPLAY: Final = "replay"
"""Field cited by a figure read from a replay of a published case."""

CONFIGURATIONS: Final[Mapping[str, str]] = {
    "lev14-cash10": "Reference fund (leverage 1.4x, cash buffer 10)",
    "lev24-cash10": "Leverage 2.4x",
    "lev44-cash10": "Leverage 4.4x",
    "lev64-cash10": "Leverage 6.4x",
    "lev14-cash5": "Cash buffer 5",
    "lev14-cash20": "Cash buffer 20",
}
"""Configurations of the study, in display order. The other grid files have no results."""
FUNDING: Final[Mapping[str, str]] = {
    "normal": "Normal funding",
    "tightened": "Tightened funding",
    "severe": "Severe funding",
}
MARKETS: Final[Mapping[str, str]] = {
    "full": "Full-sample market",
    "rate_stressed": "Rate-stressed market",
    "equity_stressed": "Equity-stressed market",
}
LAWS: Final[Mapping[str, str]] = {
    "student_t": "Fat-tailed moves",
    "gaussian": "Normal-distribution moves",
}
POLICIES: Final[Mapping[str, str]] = {
    "no_sales": "Never sells",
    "waterfall": "Waterfall",
    "buffer": "Buffer",
    "borrowed_buffer": "Borrowed buffer",
    "rolling_horizon": "Optimising",
}
RULE_POLICIES: Final = ("no_sales", "waterfall", "buffer", "borrowed_buffer")
POLICY_TEXT: Final[Mapping[str, tuple[str, str]]] = {
    "no_sales": (
        "Meets margin calls with free securities where possible and pays cash needs from "
        "free cash, then uncommitted borrowing, then the standby facility.",
        "Pledges free Treasuries, shortest maturity first, against coverage calls and never "
        "sells or unwinds an asset.",
    ),
    "waterfall": (
        "Pays as Never sells does and also looks one business day ahead, raising any "
        "projected cash shortfall by sales.",
        "Sells free Treasuries shortest first, then unwinds pledged Treasuries the day before "
        "the lender is due, then sells equities within the daily limit.",
    ),
    "buffer": (
        "Acts as Waterfall and also restores free cash to the opening level by selling, "
        "borrowing only what sales cannot cover in time.",
        "Sells in the Waterfall order to rebuild the cash buffer and borrows only what sales "
        "cannot cover in time.",
    ),
    "borrowed_buffer": (
        "Acts as Buffer, but restores free cash by borrowing first and selling only what "
        "borrowing cannot cover.",
        "Pledges free Treasuries to new borrowing to rebuild the cash buffer and sells only "
        "for the remainder.",
    ),
    "rolling_horizon": (
        "Plans the next five business days at each decision and acts on the first, "
        "minimising unmet payments first, then keeping a cash buffer, then minimising costs.",
        "Chooses sales, unwinds, pledges and borrowing together. The planning counts known "
        "coupons and cash released earlier as inflows; the other policies do not.",
    ),
}
"""Description and collateral behaviour of each policy, from the policy modules and the
technical report."""
DEALERS: Final[Mapping[str, str]] = {"dealer_a": "Dealer A", "dealer_b": "Dealer B"}
PARTIES: Final[Mapping[str, str]] = {**DEALERS, "repo_lender": "Repo lender"}
ASSETS: Final[Mapping[str, str]] = {
    "T2": "Treasury note maturing 31 December 2027",
    "T5": "Treasury note maturing 15 January 2031",
    "T10": "Treasury note maturing 15 November 2035",
    "EQ": "Equity index portfolio",
}
LOCATIONS: Final[Mapping[str, str]] = {
    "free": "Unencumbered",
    "repo_pool": "Pledged to the repo lender",
    "standby_pool": "Pledged to the standby facility",
    "custodian_dealer_a": "Independent amount at custodian, Dealer A",
    "custodian_dealer_b": "Independent amount at custodian, Dealer B",
}
TRANCHES: Final[Mapping[str, str]] = {
    "overnight": "Overnight repo",
    "term_1": "Term repo, first maturity",
    "term_2": "Term repo, second maturity",
}
COMMITMENT: Final[Mapping[str, str]] = {
    "uncommitted": "Uncommitted: the lender decides each morning",
    "committed": "Committed to maturity",
}
OBLIGATIONS: Final[Mapping[str, str]] = {
    "overnight_repo": "Overnight repo repayment and interest",
    "incremental_borrowing": "Uncommitted borrowing repayment and interest",
    "term_repo": "Term repo repayment at maturity",
    "standby_interest": "Standby facility interest",
    "standby_principal": "Standby facility repayment",
    "repo_pool_top_up": "Securities top-up of the repo pool",
    "standby_pool_top_up": "Securities top-up of the standby pool",
    "independent_amount_delivery": "Independent amount delivered in securities",
    "repo_deficit_cash": "Repo margin call paid in cash",
    "standby_deficit_cash": "Standby margin call paid in cash",
    "independent_amount_deficit_cash": "Independent amount call paid in cash",
    "variation_margin": "Variation margin",
    "close_out": "Close-out payment",
    "collateral_interest": "Interest on collateral",
    "commitment_fee": "Standby commitment fee",
}
DEADLINES: Final[Mapping[str, tuple[str, str]]] = {
    "secured_funding_payments": ("Secured funding payments, 11:00 to 15:15", "15:15"),
    "securities_top_ups": ("Securities top-ups, 11:00 to 15:15", "15:15"),
    "independent_amount_deliveries": ("Independent amount deliveries, 11:00 to 15:15", "15:15"),
    "securities_deadline": ("Securities deadline", "15:15"),
    "cash_deadline": ("Cash deadline", "18:45"),
}
"""Settlement position of each obligation: label and the clock time by which it is due."""
STATUSES: Final[Mapping[str, str]] = {
    "paid": "Paid in full",
    "discharged": "Met earlier in securities, no cash paid",
    "failed": "Missed: liquidity failure",
    "unpaid": "Not paid: an earlier obligation failed",
    "overdue": "Overdue within a grace period",
    "void": "Void after a dealer default",
    "outstanding": "Outstanding",
}
FORMS: Final[Mapping[str, str]] = {"cash": "Cash", "securities": "Securities"}

DECISIONS: Final[Mapping[str, str]] = {
    "sell": "Sale",
    "unwind": "Sale of a pledged Treasury",
    "borrow": "Uncommitted borrowing",
    "draw_standby": "Standby facility draw",
}
"""Decisions shown on the ledger; collateral releases and pledges are not listed."""
VARIANTS: Final[Mapping[str, str]] = {
    "renewal_notice_days:0": "Term renewal notice of 0 days instead of 2",
    "renewal_notice_days:1": "Term renewal notice of 1 day instead of 2",
    "received_margin_use:restricted": "Margin received from dealers cannot be reused",
    "same_cutoff_netting:on": "Margin with both dealers netted at the same cut-off",
    "independent_amount_custody:held_by_dealer": "Independent amount held by the dealer",
    "grace_period_days:1": "One-day grace period on dealer obligations",
    "pledged_unwind:not_allowed": "Pledged Treasuries cannot be sold",
    "repo_tenor:all_overnight": "All repo overnight",
    "repo_tenor:all_term": "All repo term",
    "nav_decline_termination:on": "Dealers may terminate on a NAV decline",
    "standby_limit:0.0": "No standby facility (limit 0 instead of 5)",
    "standby_limit:10.0": "Standby limit 10 instead of 5",
}
"""Contract-term variants, each changed alone from the reference terms."""
TRADES: Final[Mapping[tuple[str, str], str]] = {
    ("equity_forward", "short"): "Short equity index forward",
    ("overnight_index_swap", "pay_fixed"): "Pay-fixed overnight index swap",
}

NOT_RUN: Final = (
    "Not computed: this combination of fund, funding and market conditions was not modelled. "
    "Nothing is estimated or filled in."
)
NOT_RUN_OPTIMISING: Final = (
    "Not computed: the optimising policy was assessed in four combinations of fund, funding "
    "and market conditions only."
)
NO_SURVIVOR: Final = "No trial reached day 30 without a failure."
NO_FAILING_TRIAL: Final = "No trial failed, so there is nothing to measure at failure."
WEIGHTED: Final = (
    "Estimated on a targeted sample of trials with sampling weights; the count is that of the "
    "sample."
)
SAMPLED_PAIRS: Final = "Estimated on a targeted sample of paired trials with sampling weights."
NONE_EVERY_PUBLISHED: Final = (
    "No failure observed on any trial of this case; the upper end is the one-sided 95% bound "
    "for zero failures published in the record of the case."
)
NONE_EVERY_COUNTED: Final = (
    "No failure observed on any trial of this case; the upper end is the one-sided 95% bound "
    "that follows from the published count of trials."
)
NONE_SAMPLED_PUBLISHED: Final = (
    "Observed on a sample of the trials of this case; the upper end is the one-sided 95% "
    "bound published in the record of the case for the weighted sample."
)
NONE_SAMPLED: Final = (
    "Observed on a sample of the trials of this case; no bound is published for a sample of "
    "this kind."
)
UNDERFLOW: Final = "Below the smallest value reported: effectively zero."
REPLAYED: Final = (
    "Day-by-day ledger recomputed from the published flat-market case; the outcome matches "
    "the published record exactly."
)
DISCLOSURE: Final = (
    "The optimising policy's planning counts known coupons and cash released earlier as "
    "inflows; the projections of the other policies do not."
)
CONDITIONING: Final = (
    "Every figure is modelled for one synthetic fund and holds only for the stated fund, "
    "funding regime, market regime and policy. No unconditional failure probability is "
    "stated."
)
FAILURE_DEFINITION: Final = (
    "A liquidity failure is the first contractual payment or delivery not met in full at the "
    "deadline. Insolvency, a NAV at or below zero, is recorded separately and is not a "
    "liquidity failure."
)
NUMERICAL_DEFINITION: Final = (
    "A failure with an unmet amount below about one US dollar is a negligible failure and is "
    "counted apart from economically significant failures; both are failures under the "
    "contract."
)

Json = object
Labelled = dict[str, str]

_STEP = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


# Reading ----------------------------------------------------------------------------------


def _at(record: Json, path: str) -> Json:
    """The value at a dotted JSON path with list indices, such as ``a.b[2].c``.

    Raises:
        SiteError: If a step does not exist.
    """
    found = record
    for name, index in _STEP.findall(path):
        if index:
            if not isinstance(found, list) or int(index) >= len(found):
                raise SiteError(f"no item [{index}] in {path}")
            found = found[int(index)]
        else:
            if not isinstance(found, dict) or name not in found:
                raise SiteError(f"no field {name!r} in {path}")
            found = found[name]
    return found


def _mapping(value: Json) -> Mapping[str, Json]:
    if not isinstance(value, dict):
        raise SiteError(f"expected a mapping, got {type(value).__name__}")
    return value


def _sequence(value: Json) -> Sequence[Json]:
    if not isinstance(value, list):
        raise SiteError(f"expected a list, got {type(value).__name__}")
    return value


def _number(value: Json) -> float | None:
    """A published number; None for null and for the encoded non-finite numbers of the
    records (an unbounded end of an interval is exported as no bound)."""
    if value is None:
        return None
    if isinstance(value, dict) and value.get("$float") in ("nan", "inf", "-inf"):
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SiteError(f"expected a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _text(value: Json) -> str:
    if not isinstance(value, str):
        raise SiteError(f"expected a string, got {value!r}")
    return value


def _int(value: Json) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SiteError(f"expected an integer, got {value!r}")
    return value


def _read(
    context: SiteContext,
    file: str,
    path: str,
    unit: str,
    *,
    note: str | None = None,
    trials: int | None = None,
) -> dict[str, object]:
    """The number at ``path`` of a file as a figure citing that file and path."""
    value = _number(_at(context.load(file), path))
    if value is None:
        raise SiteError(f"{file}: {path} holds no number")
    return figure(value, unit, file, path, note=note, trials=trials)


def _estimate(
    context: SiteContext,
    file: str,
    path: str,
    unit: str = "share",
    *,
    note: str | None = None,
) -> dict[str, object]:
    """A published estimate (``estimate``, ``lower``, ``upper``, ``events``, ``trials``) as
    a figure; zero events give "no failure observed" with the one-sided upper bound."""
    item = _mapping(_at(context.load(file), path))
    value = _number(item.get("estimate"))
    events = item.get("events")
    trials = item.get("trials")
    lower = _number(item.get("lower"))
    upper = _number(item.get("upper"))
    if value is None:
        raise SiteError(f"{file}: {path} holds no estimate")
    count = None if events is None else _int(events)
    total = None if trials is None else _int(trials)
    status = "computed"
    if count == 0 and item.get("one_sided") is True:
        status = "no_failure_observed"
        if total is None and item.get("included") is not None:
            # A weighted estimate publishes the trials it is taken over as ``included``.
            total = _int(item["included"])
            counted = "The trial count is the published field included beside the estimate."
            note = counted if note is None else f"{note} {counted}"
    return figure(
        value,
        unit,
        file,
        f"{path}.estimate",
        status=status,
        lower=lower,
        upper=upper,
        events=count,
        trials=total,
        note=note,
    )


def _mean(
    context: SiteContext, file: str, path: str, unit: str = "usd_m", *, mean: str = "mean"
) -> dict[str, object]:
    """A published mean with its interval; not applicable when no trial is in it."""
    found = _at(context.load(file), path)
    if found is None:
        return figure(None, unit, file, path, status="not_applicable", note=NO_SURVIVOR)
    item = _mapping(found)
    value = _number(item.get(mean))
    count = item.get("n_paths")
    if value is None:
        return figure(None, unit, file, f"{path}.{mean}", status="not_applicable", note=NO_SURVIVOR)
    lower = _number(item.get("lower", item.get("mean_lower")))
    upper = _number(item.get("upper", item.get("mean_upper")))
    return figure(
        value,
        unit,
        file,
        f"{path}.{mean}",
        lower=lower,
        upper=upper,
        trials=None if count is None else _int(count),
    )


def _p_value(context: SiteContext, file: str, path: str) -> dict[str, object]:
    """A Holm-adjusted exact p-value; a value that underflows double precision is published
    as a statement and exported without a value."""
    value = _at(context.load(file), path)
    if isinstance(value, str):
        return figure(None, "share", file, path, note=UNDERFLOW)
    return _read(context, file, path, "share")


def _not_computed(unit: str, file: str, path: str, note: str) -> dict[str, object]:
    return figure(None, unit, file, path, status="not_computed", note=note)


def _labelled(key: str, labels: Mapping[str, str]) -> Labelled:
    """A key with its display label.

    Raises:
        SiteError: If the key has no label.
    """
    if key not in labels:
        raise SiteError(f"no label for {key!r}")
    return {"key": key, "label": labels[key]}


def _choices(labels: Mapping[str, str]) -> list[Labelled]:
    return [_labelled(key, labels) for key in labels]


def _cell_parts(key: str) -> dict[str, str]:
    """Fields of a cell or design key, ``name=value`` parts after the kind."""
    return dict(part.split("=", 1) for part in key.split("|")[1:] if "=" in part)


def _funding_key(value: str) -> str:
    return value.removeprefix("regime:")


def _percent(value: float) -> str:
    text = f"{value * 100:.2f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _amount(value: float) -> str:
    return f"{value:g}"


def _date(value: dt.date) -> str:
    return value.isoformat()


# Published records -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Indexed:
    """Position of an entry in a published list and the entry itself."""

    path: str
    entry: Mapping[str, Json]


def _resilience(context: SiteContext) -> dict[tuple[str, str, str, str], _Indexed]:
    """Resilience cells of the headline record by (configuration, funding, market, policy)."""
    found: dict[tuple[str, str, str, str], _Indexed] = {}
    for index, item in enumerate(_sequence(context.headline()["resilience"])):
        entry = _mapping(item)
        key = (
            _text(entry["configuration"]),
            _text(entry["funding"]),
            _text(entry["covariance"]),
            _text(entry["policy"]),
        )
        found[key] = _Indexed(f"payload.resilience[{index}]", entry)
    return found


def _claims(context: SiteContext, file: str) -> list[_Indexed]:
    """Entries of a claim-register file."""
    claims = _sequence(_at(context.load(file), "payload.claims"))
    return [_Indexed(f"payload.claims[{i}]", _mapping(item)) for i, item in enumerate(claims)]


def _by_subject(context: SiteContext, file: str) -> dict[str, _Indexed]:
    return {_text(item.entry["subject"]): item for item in _claims(context, file)}


def _not_run(context: SiteContext) -> dict[tuple[str, str, str], _Indexed]:
    """Resilience combinations entered as not computed, by (configuration, funding, market)."""
    found: dict[tuple[str, str, str], _Indexed] = {}
    for item in _claims(context, FAILURE_RECORD):
        subject = _text(item.entry["subject"])
        if not subject.startswith("resilience|") or item.entry["status"] != "not_computed":
            continue
        parts = _cell_parts(subject)
        found[(parts["cfg"], _funding_key(parts["fund"]), parts["cov"])] = item
    return found


def _optimising(context: SiteContext) -> dict[tuple[str, str, str], _Indexed]:
    """Weighted incidence of the optimising policy by (configuration, funding, market)."""
    found: dict[tuple[str, str, str], _Indexed] = {}
    for item in _claims(context, FAILURE_RECORD):
        subject = _text(item.entry["subject"])
        parts = _cell_parts(subject)
        if (
            parts.get("policy") != "rolling_horizon"
            or parts.get("sens") != "reference"
            or parts.get("terms") != "reference"
            or item.entry["status"] != "reported"
        ):
            continue
        found[(parts["cfg"], _funding_key(parts["fund"]), parts["cov"])] = item
    return found


def _combinations(
    context: SiteContext,
) -> list[tuple[str, str, str]]:
    """Every (configuration, funding, market) of the study, computed or not, in display
    order."""
    computed = {key[:3] for key in _resilience(context)}
    missing = set(_not_run(context))
    ordered = [
        (configuration, funding, market)
        for configuration in CONFIGURATIONS
        for funding in FUNDING
        for market in MARKETS
    ]
    unknown = (computed | missing) - set(ordered)
    if unknown:
        raise SiteError(f"published combinations without a label: {sorted(unknown)}")
    return [key for key in ordered if key in computed or key in missing]


def _policy_incidence(
    context: SiteContext, key: tuple[str, str, str], policy: str
) -> dict[str, object]:
    """Failure incidence of one policy in one combination, or why it is not computed."""
    if policy == "rolling_horizon":
        optimising = _optimising(context).get(key)
        if optimising is None:
            path = "payload.claims"
            return _not_computed("share", FAILURE_RECORD, path, NOT_RUN_OPTIMISING)
        path = f"{optimising.path}.value.weighted_incidence.contractual"
        return _estimate(context, FAILURE_RECORD, path, note=WEIGHTED)
    cell = _resilience(context).get((*key, policy))
    if cell is None:
        missing = _not_run(context)[key]
        return _not_computed("share", FAILURE_RECORD, f"{missing.path}.reason", NOT_RUN)
    return _estimate(context, HEADLINE, f"{cell.path}.failure_incidence")


def _solvency(context: SiteContext, subject: str) -> dict[str, object] | None:
    """Solvency at failure of one cell: the share of failing trials with positive NAV and
    the median ratio of NAV at failure to opening NAV; None when no trial failed.

    Raises:
        SiteError: If the cell has no reported solvency record.
    """
    item = _by_subject(context, SOLVENCY_RECORD).get(subject)
    if item is None or item.entry["status"] != "reported":
        raise SiteError(f"no reported solvency record for {subject}")
    value = _mapping(item.entry["value"])
    if value["positive_nav_share"] is None:
        return None
    ratio = f"{item.path}.value.ratio_median"
    found = _mapping(_at(context.load(SOLVENCY_RECORD), ratio))
    return {
        "positive_nav_share": _estimate(
            context, SOLVENCY_RECORD, f"{item.path}.value.positive_nav_share"
        ),
        "nav_ratio_median": figure(
            _number(found["value"]),
            "ratio",
            SOLVENCY_RECORD,
            f"{ratio}.value",
            lower=_number(found.get("lower")),
            upper=_number(found.get("upper")),
        ),
    }


def _solvency_summary(context: SiteContext) -> dict[str, object]:
    """Solvency at failure over every published cell with failures: how many there are, in
    how many every failing trial had positive NAV, and the range of the median ratio of NAV
    at failure to opening NAV."""
    with_failures: list[_Indexed] = []
    for item in _claims(context, SOLVENCY_RECORD):
        if item.entry["status"] != "reported":
            continue
        value = _mapping(item.entry["value"])
        if value["positive_nav_share"] is not None:
            with_failures.append(item)
    positive = [
        item
        for item in with_failures
        if _number(_mapping(_mapping(item.entry["value"])["positive_nav_share"])["estimate"]) == 1.0
    ]
    ratios = [
        _number(_mapping(_mapping(item.entry["value"])["ratio_median"])["value"])
        for item in with_failures
    ]
    known = [value for value in ratios if value is not None]
    if not known:
        raise SiteError("no median NAV ratio at failure is published")
    field = "payload.claims[*].value"
    return {
        "cells_with_failures": figure(
            len(with_failures), "count", SOLVENCY_RECORD, f"{field}.positive_nav_share"
        ),
        "cells_all_failures_solvent": figure(
            len(positive), "count", SOLVENCY_RECORD, f"{field}.positive_nav_share.estimate"
        ),
        "nav_ratio_median_lowest": figure(
            min(known), "ratio", SOLVENCY_RECORD, f"{field}.ratio_median.value"
        ),
        "nav_ratio_median_highest": figure(
            max(known), "ratio", SOLVENCY_RECORD, f"{field}.ratio_median.value"
        ),
        "statement": (
            "In every modelled condition with failures, each failing trial still had positive "
            "NAV when the payment was missed: the fund ran out of usable cash while solvent."
        ),
    }


# Configurations ---------------------------------------------------------------------------


def _config_file(configuration: str) -> str:
    return f"config/grid/{configuration}.json"


def _fund(context: SiteContext, configuration: str) -> FundConfig:
    return load_fund_config(context.root / _config_file(configuration))


def _report(context: SiteContext, configuration: str) -> OpeningReport:
    return opening_report(_fund(context, configuration))


def _opening(report: Mapping[str, Json], file: str, path: str, unit: str) -> dict[str, object]:
    """A figure of the opening report, citing the configuration and the report field."""
    value = _number(_at(report, path))
    if value is None:
        raise SiteError(f"{file}: opening report field {path} holds no number")
    return figure(value, unit, file, f"opening:{path}")


def _balance_sheet(report: Mapping[str, Json], file: str) -> dict[str, object]:
    fields = {
        "cash": "Free cash",
        "cash_independent_amount": "Cash posted as independent amount",
        "treasuries": "Treasury notes",
        "equity": "Equity index portfolio",
        "derivatives": "Derivatives at market value",
        "total_assets": "Total assets",
        "repo": "Repo borrowing",
        "repo_accrued_interest": "Accrued repo interest",
        "uncommitted": "Uncommitted borrowing drawn",
        "standby": "Standby facility drawn",
        "total_liabilities": "Total liabilities",
        "nav": "Net asset value",
    }
    rows = [
        {
            "key": name,
            "label": label,
            "value": _opening(report, file, f"balance_sheet.{name}", "usd_m"),
        }
        for name, label in fields.items()
    ]
    return {
        "rows": rows,
        "leverage": _opening(report, file, "balance_sheet.leverage", "ratio"),
    }


def _inventory(report: Mapping[str, Json], file: str) -> list[dict[str, object]]:
    """Market value of every line by location at the opening close."""
    rows: list[dict[str, object]] = []
    for index, item in enumerate(_sequence(report["inventory"])):
        line = _mapping(item)
        base = f"inventory[{index}]"
        locations: list[dict[str, object]] = [
            {
                **_labelled(name, LOCATIONS),
                "value": _opening(report, file, f"{base}.{name}", "usd_m"),
            }
            for name in ("free", "repo_pool", "standby_pool")
        ]
        for position, pair in enumerate(_sequence(line["custodian"])):
            dealer = _text(_sequence(pair)[0])
            locations.append(
                {
                    **_labelled(f"custodian_{dealer}", LOCATIONS),
                    "value": _opening(report, file, f"{base}.custodian[{position}][1]", "usd_m"),
                }
            )
        rows.append(
            {
                "asset": _labelled(_text(line["line_id"]), ASSETS),
                "holding": _opening(report, file, f"{base}.holding", "usd_m"),
                "locations": locations,
            }
        )
    return rows


def _encumbrance(context: SiteContext, report: Mapping[str, Json], file: str) -> dict[str, object]:
    """Pledges at opening: the repo pool against the repo, and the independent amounts."""
    checks = _sequence(report["checks"])
    names = [_text(_mapping(check)["name"]) for check in checks]
    coverage = names.index("repo.coverage")
    dealers: list[dict[str, object]] = []
    for index, item in enumerate(_sequence(report["independent_amounts"])):
        dealer = _text(_mapping(item)["dealer_id"])
        base = f"independent_amounts[{index}]"
        dealers.append(
            {
                "dealer": _labelled(dealer, DEALERS),
                "required": _opening(report, file, f"{base}.requirement", "usd_m"),
                "posted_securities": _opening(report, file, f"{base}.posted_securities", "usd_m"),
                "posted_cash": _opening(report, file, f"{base}.posted_cash", "usd_m"),
                "valued": _opening(report, file, f"{base}.valued", "usd_m"),
            }
        )
    return {
        "repo_pool": _opening(report, file, "repo_pool", "usd_m"),
        "repo_coverage_required": _opening(
            report, file, f"checks[{coverage}].requirement", "usd_m"
        ),
        "repo_coverage_provided": _opening(report, file, f"checks[{coverage}].provided", "usd_m"),
        "unencumbered_treasuries": _opening(report, file, "unencumbered_treasuries", "usd_m"),
        "independent_amounts": dealers,
    }


def _tranches(context: SiteContext, file: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, item in enumerate(_sequence(_at(context.load(file), "repo.tranches"))):
        tranche = _mapping(item)
        base = f"repo.tranches[{index}]"
        maturity = tranche["maturity"]
        rows.append(
            {
                **_labelled(_text(tranche["tranche_id"]), TRANCHES),
                "principal": _read(context, file, f"{base}.principal", "usd_m"),
                "commitment": _labelled(_text(tranche["commitment"]), COMMITMENT),
                "maturity_day": None
                if maturity is None
                else _read(context, file, f"{base}.maturity.day", "days"),
                "maturity_date": None if maturity is None else _text(_mapping(maturity)["date"]),
                "spread": _read(context, file, f"{base}.spread", "rate"),
            }
        )
    return rows


def _trade_label(trade: Mapping[str, Json]) -> str:
    key = (_text(trade["instrument"]), _text(trade["position"]))
    if key not in TRADES:
        raise SiteError(f"no label for the trade type {key}")
    label = TRADES[key]
    if _text(trade["trade_id"]).endswith("-ADD"):
        return f"Additional {label[0].lower()}{label[1:]}"
    return label


def _derivatives(
    context: SiteContext, report: Mapping[str, Json], file: str
) -> list[dict[str, object]]:
    """Trades by dealer with their notional, and the margin terms of each agreement."""
    raw = _mapping(context.load(file))
    trades = list(enumerate(_sequence(raw["trades"])))
    agreements = list(enumerate(_sequence(raw["agreements"])))
    positions = {
        _text(_mapping(item)["dealer_id"]): index
        for index, item in enumerate(_sequence(report["independent_amounts"]))
    }
    rows: list[dict[str, object]] = []
    for index, item in agreements:
        dealer = _text(_mapping(item)["dealer_id"])
        vm = f"agreements[{index}].variation_margin"
        ia = f"agreements[{index}].independent_amount"
        dealer_trades: list[dict[str, object]] = []
        for position, found in trades:
            trade = _mapping(found)
            if trade["netting_set"] != dealer:
                continue
            maturity = trade.get("maturity", trade.get("settlement_date"))
            dealer_trades.append(
                {
                    "key": _text(trade["trade_id"]),
                    "label": _trade_label(trade),
                    "notional": _read(context, file, f"trades[{position}].notional", "usd_m"),
                    "maturity_date": _text(maturity),
                }
            )
        held = positions[dealer]
        rows.append(
            {
                "dealer": _labelled(dealer, DEALERS),
                "trades": dealer_trades,
                "variation_margin": {
                    "threshold": _read(context, file, f"{vm}.threshold", "usd_m"),
                    "minimum_transfer": _read(
                        context, file, f"{vm}.minimum_transfer_amount", "usd_m"
                    ),
                    "rounding": _read(context, file, f"{vm}.rounding", "usd_m"),
                    "call_lag": _read(context, file, f"{vm}.call_lag_days", "days"),
                    "call_time": _text(_at(raw, f"{vm}.call_time"))[:5],
                    "settlement_time": _text(_at(raw, f"{vm}.settlement_time"))[:5],
                    "collateral": "Cash in US dollars",
                },
                "independent_amount": {
                    "equity_forward_rate": _read(
                        context, file, f"{ia}.equity_forward_rate", "share"
                    ),
                    "swap_rate_2y_to_5y": _read(
                        context, file, f"{ia}.swap_rates.from_2y_to_5y", "share"
                    ),
                    "swap_rate_above_5y": _read(
                        context, file, f"{ia}.swap_rates.above_5y", "share"
                    ),
                    "call_threshold": _read(context, file, f"{ia}.call_threshold", "usd_m"),
                    "test_time": _text(_at(raw, f"{ia}.test_time"))[:5],
                    "custody": "Segregated custodian",
                    "required": _opening(
                        report, file, f"independent_amounts[{held}].requirement", "usd_m"
                    ),
                    "posted": _opening(
                        report, file, f"independent_amounts[{held}].posted_securities", "usd_m"
                    ),
                },
            }
        )
    return rows


def _liquidity(context: SiteContext, report: Mapping[str, Json], file: str) -> dict[str, object]:
    """Free liquidity at opening and the undrawn borrowing lines."""
    inventory = _sequence(report["inventory"])
    equity = next(
        index for index, item in enumerate(inventory) if _mapping(item)["line_id"] == "EQ"
    )
    cash = _number(_at(report, "balance_sheet.cash"))
    treasuries = _number(report["unencumbered_treasuries"])
    if cash is None or treasuries is None:
        raise SiteError(f"{file}: no free cash or unencumbered Treasuries")
    return {
        "free_cash": _opening(report, file, "balance_sheet.cash", "usd_m"),
        "unencumbered_treasuries": _opening(report, file, "unencumbered_treasuries", "usd_m"),
        "free_equity": _opening(report, file, f"inventory[{equity}].free", "usd_m"),
        "cash_and_unencumbered_treasuries": figure(
            cash + treasuries,
            "usd_m",
            file,
            "opening:balance_sheet.cash + opening:unencumbered_treasuries",
        ),
        "uncommitted_line": _read(context, file, "uncommitted.cap_headroom", "usd_m"),
        "standby_limit": _read(context, file, "standby.limit", "usd_m"),
    }


def _resilience_rows(context: SiteContext, configuration: str) -> list[dict[str, object]]:
    """Every funding and market combination of a configuration: why it is not computed, or
    the failure incidence and solvency at failure of each policy."""
    rows: list[dict[str, object]] = []
    cells = _resilience(context)
    missing = _not_run(context)
    for key in _combinations(context):
        if key[0] != configuration:
            continue
        _, funding, market = key
        row: dict[str, object] = {
            "funding": _labelled(funding, FUNDING),
            "market": _labelled(market, MARKETS),
        }
        if key in missing:
            path = f"{missing[key].path}.reason"
            row["computed"] = False
            row["reason"] = _not_computed("share", FAILURE_RECORD, path, NOT_RUN)
            row["policies"] = []
            rows.append(row)
            continue
        policies: list[dict[str, object]] = []
        for policy in POLICIES:
            cell = cells.get((*key, policy))
            policies.append(
                {
                    "policy": _labelled(policy, POLICIES),
                    "incidence": _policy_incidence(context, key, policy),
                    "solvency": None
                    if cell is None
                    else _solvency(context, _text(cell.entry["cell"])),
                }
            )
        row["computed"] = True
        row["policies"] = policies
        rows.append(row)
    return rows


def _horizon(context: SiteContext) -> dict[str, object]:
    file = _config_file(REFERENCE)
    fund = _fund(context, REFERENCE)
    grid = grid_from_settings(fund.time)
    days = fund.time.horizon_days
    return {
        "days": _read(context, file, "time.horizon_days", "days"),
        "as_of": _date(fund.time.as_of),
        "first_day": _date(grid.dates[1]),
        "last_day": _date(grid.dates[days]),
        "stress_start_day": _read(context, REGIME_FILE, "onset_day", "days"),
        "currency": "USD millions",
    }


def institution(context: SiteContext) -> dict[str, object]:
    """The ``institution`` dataset: the opening profile and resilience of every
    configuration."""
    profiles: list[dict[str, object]] = []
    for configuration, label in CONFIGURATIONS.items():
        file = _config_file(configuration)
        report = _mapping(_report(context, configuration).model_dump(mode="json"))
        profiles.append(
            {
                "key": configuration,
                "label": label,
                "balance_sheet": _balance_sheet(report, file),
                "liquidity": _liquidity(context, report, file),
                "inventory": _inventory(report, file),
                "encumbrance": _encumbrance(context, report, file),
                "repo": _tranches(context, file),
                "derivatives": _derivatives(context, report, file),
                "hedge_ratio": _opening(report, file, "hedge.hedge_ratio", "ratio"),
                "resilience": _resilience_rows(context, configuration),
            }
        )
    return {
        "horizon": _horizon(context),
        "configurations": profiles,
        "funding_regimes": _choices(FUNDING),
        "markets": _choices(MARKETS),
        "law": _labelled("student_t", LAWS),
        "policies": [
            {**_labelled(key, POLICIES), "description": POLICY_TEXT[key][0]} for key in POLICIES
        ],
        "dealers": _choices(DEALERS),
        "solvency": _solvency_summary(context),
        "conditioning": CONDITIONING,
        "failure_definition": FAILURE_DEFINITION,
        "numerical_scale": NUMERICAL_DEFINITION,
        "optimising_disclosure": DISCLOSURE,
    }


# Funding ------------------------------------------------------------------------------------


def _clock(context: SiteContext, file: str, path: str) -> str:
    return _text(_at(context.load(file), path))[:5]


def _repo_terms(context: SiteContext) -> dict[str, object]:
    file = _config_file(REFERENCE)
    return {
        "tranches": _tranches(context, file),
        "eligible_collateral": "Treasury notes, in one pool for all tranches",
        "haircut": _read(context, file, "repo.haircut", "share"),
        "interest": "Overnight SOFR plus the tranche spread",
        "rollover_notice_time": _clock(context, file, "repo.rollover_notice_time"),
        "renewal_notice": _read(context, file, "repo.term_renewal_notice_days", "days"),
        "renewal_term": _read(context, file, "repo.renewal_term_days", "days"),
        "renewal_spread": _read(context, file, "repo.renewal_spread", "rate"),
        "coverage_test_time": _clock(context, file, "repo.coverage_test_time"),
        "coverage_marks": "Prior close",
        "coverage_requirement": "Principal plus accrued interest",
        "call_threshold": _read(context, file, "repo.call_threshold", "usd_m"),
        "securities_deadline": _clock(context, file, "repo.securities_deadline"),
        "cash_deadline": _clock(context, file, "repo.cash_deadline"),
        "maturity_deadline": _clock(context, file, "repo.maturity_deadline"),
        "unwind_settlement": _read(context, file, "repo.unwind_settlement_lag_days", "days"),
        "haircut_change_notice_time": _clock(context, file, "repo.haircut_change_notice_time"),
        "haircut_change_lag": _read(context, file, "repo.haircut_change_lag_days", "days"),
    }


def _standby_terms(context: SiteContext) -> dict[str, object]:
    file = _config_file(REFERENCE)
    return {
        "limit": _read(context, file, "standby.limit", "usd_m"),
        "commitment_end": _text(_at(context.load(file), "standby.commitment_end")),
        "treasury_haircut": _read(context, file, "standby.treasury_haircut", "share"),
        "equity_haircut": _read(context, file, "standby.equity_haircut", "share"),
        "equity_max_share": _read(context, file, "standby.equity_max_share_of_drawn", "share"),
        "nav_floor": _read(context, file, "standby.min_nav_fraction", "share"),
        "commitment_fee": _read(context, file, "standby.commitment_fee_rate", "rate"),
        "drawn_spread": _read(context, file, "standby.drawn_spread", "rate"),
        "tenor": _read(context, file, "standby.tenor_days", "days"),
        "request_time": _clock(context, file, "standby.request_time"),
        "settlement_time": _clock(context, file, "standby.settlement_time"),
        "ends_when": (
            "The commitment ends permanently if NAV falls below the floor, a liquidity failure "
            "occurs, anything is overdue to the lender or any obligation is past the deadline."
        ),
    }


def _uncommitted_terms(context: SiteContext) -> dict[str, object]:
    file = _config_file(REFERENCE)
    return {
        "headroom": _read(context, file, "uncommitted.cap_headroom", "usd_m"),
        "spread": _read(context, file, "uncommitted.spread", "rate"),
        "tenor": _read(context, file, "uncommitted.tenor_days", "days"),
        "availability_notice_time": _clock(context, file, "uncommitted.availability_notice_time"),
        "request_time": _clock(context, file, "uncommitted.request_time"),
        "settlement_time": _clock(context, file, "uncommitted.settlement_time"),
        "collateral": "Treasury notes at the repo haircut",
    }


def _sale_terms(context: SiteContext) -> dict[str, object]:
    file = _config_file(REFERENCE)
    costs = []
    for level, label in (("normal", "Normal"), ("stressed", "Tightened"), ("severe", "Severe")):
        base = f"sales.costs.{level}"
        limit = _number(_at(context.load(file), f"{base}.equity_daily_limit_fraction"))
        costs.append(
            {
                "key": level,
                "label": label,
                "treasury_cost": _read(context, file, f"{base}.treasury_rate", "rate"),
                "equity_cost": _read(context, file, f"{base}.equity_rate", "rate"),
                "equity_daily_limit": None
                if limit is None
                else _read(context, file, f"{base}.equity_daily_limit_fraction", "share"),
            }
        )
    return {
        "decision_time": _clock(context, file, "sales.decision_time"),
        "execution_time": _clock(context, file, "sales.execution_time"),
        "settlement_lag": _read(context, file, "sales.settlement_lag_days", "days"),
        "cash_arrival_time": _clock(context, file, "sales.cash_arrival_time"),
        "costs": costs,
    }


def _regime_text(entry: Mapping[str, Json], onset: int, reference_haircut: float) -> str:
    """What the lender and the dealers do in one funding regime, from the regime's own
    values."""
    rollover = _number(entry["overnight_rollover_onset"])
    haircut = _number(entry["repo_haircut"])
    availability = _number(entry["uncommitted_availability"])
    multiplier = _number(entry["ia_multiplier"])
    if rollover is None or haircut is None or availability is None or multiplier is None:
        raise SiteError("a funding regime lacks a value")
    parts = [
        f"On day {onset} the lender rolls "
        + ("all overnight repo" if rollover == 1.0 else f"only {_percent(rollover)} of it"),
        f"keeps the {_percent(haircut)} haircut"
        if haircut == reference_haircut
        else f"raises the haircut to {_percent(haircut)} from the next day",
        "offers uncommitted borrowing in full"
        if availability == 1.0
        else "withdraws uncommitted borrowing",
        "renews term repo" if entry["term_renewal"] is True else "does not renew term repo",
    ]
    if rollover != 1.0:
        parts[0] = parts[0].replace("of it", "of overnight repo")
    text = ", ".join(parts[:-1]) + " and " + parts[-1] + "."
    if multiplier != 1.0:
        text += f" Dealers raise independent amounts to {_amount(multiplier)} times."
    return text


def _regimes(context: SiteContext) -> list[dict[str, object]]:
    raw = _mapping(context.load(REGIME_FILE))
    onset = _int(raw["onset_day"])
    haircut = _number(_at(context.load(_config_file(REFERENCE)), "repo.haircut"))
    if haircut is None:
        raise SiteError("the reference configuration has no repo haircut")
    reference_haircut = haircut
    rows: list[dict[str, object]] = []
    for index, item in enumerate(_sequence(raw["regimes"])):
        entry = _mapping(item)
        base = f"regimes[{index}]"
        cost = _text(entry["liquidation_cost"])
        rows.append(
            {
                **_labelled(_text(entry["name"]), FUNDING),
                "description": _regime_text(entry, onset, reference_haircut),
                "overnight_rollover": _read(
                    context, REGIME_FILE, f"{base}.overnight_rollover_onset", "share"
                ),
                "repo_haircut": _read(context, REGIME_FILE, f"{base}.repo_haircut", "share"),
                "uncommitted_availability": _read(
                    context, REGIME_FILE, f"{base}.uncommitted_availability", "share"
                ),
                "term_renewal": entry["term_renewal"] is True,
                "independent_amount_multiplier": _read(
                    context, REGIME_FILE, f"{base}.ia_multiplier", "ratio"
                ),
                "sale_costs": {"normal": "Normal", "stressed": "Tightened", "severe": "Severe"}[
                    cost
                ],
            }
        )
    return rows


# Replays of the flat-market ledger ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Replay:
    """Ledger of a replayed flat-market case, or why it is not exported."""

    ledger: dict[str, object] | None
    resources_at_failure: dict[str, object] | None
    mismatch: str | None


@functools.lru_cache(maxsize=2)
def _resolver(root: Path) -> StudyResolver:
    """The study's resolver of the repository's inputs, built once per root."""
    return StudyResolver.from_root(root)


def _same(published: Json, replayed: float | None) -> bool:
    expected = _number(published)
    if expected is None or replayed is None or math.isnan(replayed):
        return expected is None and (replayed is None or math.isnan(replayed))
    return expected == replayed


def _replay_figure(value: float) -> dict[str, object]:
    return figure(value, "usd_m", FLAT_RECORD, REPLAY)


def _replay(context: SiteContext, subject: str, outcome: Mapping[str, Json]) -> _Replay:
    """Run the published flat-market case again and read its ledger.

    The outcome of the replay must equal the published outcome field by field; otherwise
    no ledger is returned and the difference is named.
    """
    inputs = resolve_cell(_resolver(context.root), Cell.from_key(subject))
    if inputs.scenario is None:
        return _Replay(None, None, "the case is not a deterministic scenario")
    opened = open_institution(inputs.configuration, inputs.parameters)
    policy = inputs.policy()
    record = run_standard(opened, inputs.scenario, inputs.conditions, policy, PATH_OPTIONS)
    row = summarise(
        record, path_id=0, opening_nav=opened.state.nav(), beyond_range=None, policy=policy
    )
    failure = record.failure
    checks: dict[str, bool] = {
        "status": outcome["status"] == str(record.status),
        "failed": outcome["failed"] is (failure is not None),
        "failure_day": outcome["failure_day"] == row.failure_day,
        "obligation_class": outcome["obligation_class"]
        == (None if failure is None else str(failure.kind)),
        "position": outcome["position"]
        == (None if failure is None else failure.position.name.lower()),
        "counterparty": outcome["counterparty"]
        == (None if failure is None else failure.counterparty),
        "unmet_amount": _same(outcome["unmet_amount"], row.unmet_amount),
        "nav_at_failure": _same(outcome["nav_at_failure"], row.nav_at_failure),
        "min_headroom": _same(outcome["min_headroom"], row.min_headroom),
    }
    if failure is None:
        checks["terminal_free_cash"] = _same(outcome["terminal_free_cash"], row.terminal_free_cash)
        checks["terminal_free_cash_net"] = _same(
            outcome["terminal_free_cash_net"], row.terminal_free_cash_net
        )
    differing = sorted(name for name, passed in checks.items() if not passed)
    if differing:
        return _Replay(None, None, "replay differs in " + ", ".join(differing))
    return _Replay(_ledger(record), _resources(failure), None)


def _resources(failure: FailureRecord | None) -> dict[str, object] | None:
    if failure is None:
        return None
    return {
        "amount_due": _replay_figure(failure.amount),
        "free_cash": _replay_figure(failure.free_cash),
        "free_inventory_value": _replay_figure(failure.free_inventory_value),
        "nav": _replay_figure(failure.nav),
    }


def _ledger(record: PathRecord) -> dict[str, object]:
    """The ledger of a replayed case up to its failure.

    * ``days``: one row per day with free cash after the day's settlements, and headroom
      where it differs from free cash (an obligation overdue within a grace period, or minus
      the unmet amount on the failure day);
    * ``obligations``: the obligations due, grouped by class and party owed in settlement
      order, each entry in day order with
      its day, amount and, unless paid in full in cash or securities at its deadline, its
      status (an obligation met earlier by a securities delivery is "discharged" and moved no
      cash); deadline and form follow from
      the class (``_obligation_kinds``);
    * ``decisions``: sales, sales of pledged Treasuries, uncommitted borrowing and standby
      draws accepted, grouped by kind and asset, with the amount where the decision states
      one in USD.
    """
    last = record.failure.day if record.failure is not None else record.horizon_days
    amounts = {item.obligation.identifier: item.obligation.amount for item in record.obligations}
    days: list[dict[str, object]] = []
    for daily in record.daily:
        if daily.post_failure:
            break
        overdue = math.fsum(amounts[name] for name in daily.obligations_overdue)
        headroom = daily.free_cash - overdue
        if record.failure is not None and record.failure.day == daily.day:
            headroom = -record.failure.unmet_amount
        days.append(
            {
                "day": daily.day,
                "free_cash": _replay_figure(daily.free_cash),
                "headroom": None if headroom == daily.free_cash else _replay_figure(headroom),
            }
        )
    groups: dict[tuple[int, str, str], list[dict[str, object]]] = {}
    for item in record.obligations:
        obligation = item.obligation
        if obligation.day > last:
            continue
        entry: dict[str, object] = {
            "day": obligation.day,
            "amount": _replay_figure(obligation.amount),
        }
        if item.discharged:
            entry["status"] = _labelled("discharged", STATUSES)
        elif str(item.status) != "paid":
            entry["status"] = _labelled(str(item.status), STATUSES)
        group = (obligation.kind.rank, str(obligation.kind), obligation.counterparty)
        groups.setdefault(group, []).append(entry)
    obligations = [
        {
            "kind": _labelled(kind, OBLIGATIONS),
            "counterparty": _labelled(party, PARTIES),
            "entries": entries,
        }
        for (_, kind, party), entries in sorted(groups.items())
    ]
    chosen: dict[tuple[str, str], list[dict[str, object]]] = {}
    for action in record.actions:
        if not action.accepted or action.kind not in DECISIONS or action.day > last:
            continue
        amount = action.action.get("amount")
        line = action.action.get("line")
        value = (
            _replay_figure(float(amount))
            if isinstance(amount, int | float) and not isinstance(amount, bool)
            else None
        )
        asset = line if isinstance(line, str) else ""
        chosen.setdefault((action.kind, asset), []).append({"day": action.day, "amount": value})
    order = list(DECISIONS)
    decisions = [
        {
            "kind": _labelled(kind, DECISIONS),
            "asset": _labelled(asset, ASSETS) if asset else None,
            "entries": chosen[(kind, asset)],
        }
        for kind, asset in sorted(chosen, key=lambda pair: (order.index(pair[0]), pair[1]))
    ]
    return {"days": days, "obligations": obligations, "decisions": decisions}


def _obligation_kinds() -> list[dict[str, object]]:
    """Every obligation class in settlement order, with its deadline and whether it is met in
    cash or in securities."""
    rows: list[dict[str, object]] = []
    for kind in ObligationKind:
        position = kind.position.name.lower()
        label, time = DEADLINES[position]
        rows.append(
            {
                **_labelled(str(kind), OBLIGATIONS),
                "deadline": {"key": position, "label": label, "time": time},
                "form": _labelled(str(kind.form), FORMS),
            }
        )
    return rows


def _outcome(context: SiteContext, path: str, outcome: Mapping[str, Json]) -> dict[str, object]:
    """The published flat-market outcome of a case."""
    failed = outcome["failed"] is True
    found: dict[str, object] = {
        "failed": failed,
        "status": {
            "key": _text(outcome["status"]),
            "label": "Liquidity failure" if failed else "No failure on the flat market",
        },
        "min_headroom": _read(context, FLAT_RECORD, f"{path}.min_headroom", "usd_m"),
    }
    if failed:
        position = _text(outcome["position"])
        found.update(
            {
                "failure_day": _read(context, FLAT_RECORD, f"{path}.failure_day", "days"),
                "obligation": _labelled(_text(outcome["obligation_class"]), OBLIGATIONS),
                "deadline": {
                    "key": position,
                    "label": DEADLINES[position][0],
                    "time": DEADLINES[position][1],
                },
                "counterparty": _labelled(_text(outcome["counterparty"]), PARTIES),
                "unmet_amount": _read(context, FLAT_RECORD, f"{path}.unmet_amount", "usd_m"),
                "nav_at_failure": _read(context, FLAT_RECORD, f"{path}.nav_at_failure", "usd_m"),
            }
        )
    else:
        found.update(
            {
                "terminal_free_cash": _read(
                    context, FLAT_RECORD, f"{path}.terminal_free_cash", "usd_m"
                ),
                "terminal_free_cash_net": _read(
                    context, FLAT_RECORD, f"{path}.terminal_free_cash_net", "usd_m"
                ),
            }
        )
    return found


def _timelines(context: SiteContext) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """The flat-market ledger of the reference fund under every funding regime and policy
    with a published flat-market record, and the cases whose replay did not match."""
    found: dict[tuple[str, str], tuple[_Indexed, Mapping[str, Json]]] = {}
    for item in _claims(context, FLAT_RECORD):
        value = _mapping(item.entry["value"])
        case = _mapping(value["context"])
        funding = _text(case["funding"])
        if (
            case["configuration"] != REFERENCE
            or not funding.startswith("regime:")
            or case["terms"] != "reference"
            or case["sensitivity"] != "reference"
            or case["default"] != "none"
            or _number(case["standby_limit"]) != 5.0
        ):
            continue
        found[(_funding_key(funding), _text(case["policy"]))] = (item, case)
    timelines: list[dict[str, object]] = []
    mismatches: list[dict[str, object]] = []
    for funding in FUNDING:
        for policy in POLICIES:
            if (funding, policy) not in found:
                continue
            item, _ = found[(funding, policy)]
            path = f"{item.path}.value.outcome"
            outcome = _mapping(_at(context.load(FLAT_RECORD), path))
            replay = _replay(context, _text(item.entry["subject"]), outcome)
            entry: dict[str, object] = {
                "configuration": _labelled(REFERENCE, CONFIGURATIONS),
                "funding": _labelled(funding, FUNDING),
                "policy": _labelled(policy, POLICIES),
                "record": {"file": FLAT_RECORD, "field": path},
                "outcome": _outcome(context, path, outcome),
                "replayed": replay.mismatch is None,
                "note": REPLAYED
                if replay.mismatch is None
                else "Day-by-day ledger not shown: the recomputed outcome did not match the "
                "published record.",
                "ledger": replay.ledger,
                "resources_at_failure": replay.resources_at_failure,
            }
            if policy == "rolling_horizon":
                entry["disclosure"] = DISCLOSURE
            timelines.append(entry)
            if replay.mismatch is not None:
                mismatches.append(
                    {
                        "funding": _labelled(funding, FUNDING),
                        "policy": _labelled(policy, POLICIES),
                        "record": {"file": FLAT_RECORD, "field": path},
                        "reason": replay.mismatch,
                    }
                )
    return timelines, mismatches


# Drivers of failure -------------------------------------------------------------------------


def _binding(context: SiteContext) -> list[dict[str, object]]:
    """The obligation most often missed, by combination and policy, where any trial failed:
    its share of the failures, with the failure count as events."""
    shortfall = _by_subject(context, SHORTFALL_RECORD)
    rows: list[dict[str, object]] = []
    cells = _resilience(context)
    for configuration, funding, market in _combinations(context):
        for policy in RULE_POLICIES:
            cell = cells.get((configuration, funding, market, policy))
            if cell is None:
                continue
            item = shortfall[_text(cell.entry["cell"])]
            value = _mapping(item.entry["value"])
            base = f"{item.path}.value"
            row: dict[str, object] = {
                "configuration": _labelled(configuration, CONFIGURATIONS),
                "funding": _labelled(funding, FUNDING),
                "market": _labelled(market, MARKETS),
                "policy": _labelled(policy, POLICIES),
            }
            cause = value["leading_cause"]
            if cause is None:
                continue
            lead = _mapping(cause)
            position = _text(lead["position"])
            row["leading"] = {
                "obligation": _labelled(_text(lead["obligation_class"]), OBLIGATIONS),
                "counterparty": _labelled(_text(lead["counterparty"]), PARTIES),
                "deadline": {
                    "key": position,
                    "label": DEADLINES[position][0],
                    "time": DEADLINES[position][1],
                },
            }
            row["share"] = _estimate(context, SHORTFALL_RECORD, f"{base}.leading_cause.share")
            rows.append(row)
    return rows


def _variant_key(entry: Mapping[str, Json]) -> str:
    variant = _text(entry["variant"])
    if variant == "reference":
        return f"standby_limit:{_number(entry['standby_limit'])}"
    return variant


def _case_record(context: SiteContext, contrast: str, side: str) -> Mapping[str, Json] | None:
    """Published failure-incidence entry of the case of one arm of a paired contrast, found
    in the claim register by the first sixteen digits of that arm's hash in the contrast
    key; None when the register holds no reported entry for it. The entry of a case run on
    every trial is returned under ``failure_incidence`` and that of a sampled case under
    ``weighted_incidence``."""
    hashes = dict(part.split("=", 1) for part in contrast.split("|")[1:] if "=" in part)
    digest = hashes.get(side)
    if digest is None:
        return None
    wanted = f"cells/{digest[:16]}#failure_incidence"
    for item in _sequence(_at(context.load(FAILURE_RECORD), "payload.claims")):
        claim = _mapping(item)
        if claim.get("artefact") != wanted or claim.get("status") != "reported":
            continue
        value = _mapping(claim["value"])
        if "weighted_incidence" in value:
            return {"weighted_incidence": value["weighted_incidence"]}
        return {"failure_incidence": value}
    return None


def _arm_incidence(
    context: SiteContext,
    entry: Mapping[str, Json],
    path: str,
    side: str,
    *,
    every: bool,
) -> dict[str, object]:
    """Failure incidence of one arm of a paired contrast (``side`` is ``base`` or ``other``)
    as a share of the pairs. With no failing pair, ``no_failure_observed`` with zero events
    and the pairs as trials: on every trial of the case, the one-sided 95% bound the case
    record publishes for zero events (or, with no such record, the exact bound from the
    count); on a sample, the bound the case record publishes for its weighted incidence, or
    none."""
    group, kind = path.rsplit(".", 1)[-1], "contractual"
    if group == "economic_failure":
        kind = "economic"
    record = _mapping(entry[group])
    pairs = _int(record["n_pairs" if every else "sampled_pairs"])
    field = f"{path}.{side}_rate"
    rate = _number(record[f"{side}_rate"])
    if rate != 0.0:
        return _read(context, HEADLINE, field, "share", trials=pairs)
    events = _int(record[f"{side}_only"]) + _int(record["both"])
    if events != 0:
        raise SiteError(f"{HEADLINE}: {field} is zero with {events} failing pairs")
    aggregate = _case_record(context, _text(entry["contrast"]), side)
    upper: float | None = None
    if every:
        incidence = None if aggregate is None else aggregate.get("failure_incidence")
        published = _mapping(incidence) if isinstance(incidence, Mapping) else None
        if (
            published is not None
            and _number(published.get("resolution_bound")) is not None
            and _mapping(published[kind]).get("events") == 0
            and _mapping(published[kind]).get("trials") == pairs
        ):
            upper, note = _number(published["resolution_bound"]), NONE_EVERY_PUBLISHED
        else:
            upper, note = 1.0 - 0.05 ** (1.0 / pairs), NONE_EVERY_COUNTED
    else:
        weighted = None if aggregate is None else aggregate.get("weighted_incidence")
        sample = (
            _mapping(_mapping(weighted)[kind])
            if isinstance(weighted, Mapping) and kind in weighted
            else None
        )
        if (
            sample is not None
            and sample.get("events") == 0
            and sample.get("one_sided") is True
            and sample.get("included") == pairs
            and _number(sample.get("upper")) is not None
        ):
            upper, note = _number(sample["upper"]), NONE_SAMPLED_PUBLISHED
        else:
            note = NONE_SAMPLED
    return figure(
        0.0,
        "share",
        HEADLINE,
        field,
        status="no_failure_observed",
        lower=None if upper is None else 0.0,
        upper=upper,
        events=0,
        trials=pairs,
        note=note,
    )


def _contract_terms(context: SiteContext) -> list[dict[str, object]]:
    """Every published contract-term contrast: the failure incidence of the reference terms
    and of the variant on the same trials, and the change with its interval."""
    cells = _resilience(context)
    rows: list[dict[str, object]] = []
    terms = _mapping(context.headline()["contract_terms"])
    for index, item in enumerate(_sequence(terms["contrasts"])):
        entry = _mapping(item)
        base = f"payload.contract_terms.contrasts[{index}]"
        failure = _mapping(entry["failure"])
        policy = _text(entry["other_policy"])
        key = (
            _text(entry["configuration"]),
            _text(entry["funding"]),
            _text(entry["covariance"]),
            policy,
        )
        every = "difference" in failure
        if every:
            pairs = _int(failure["n_pairs"])
            reference = _arm_incidence(context, entry, f"{base}.failure", "base", every=True)
            change_field = "difference"
        else:
            pairs = _int(failure["sampled_pairs"])
            reference = _estimate(context, HEADLINE, f"{cells[key].path}.failure_incidence")
            change_field = "change"
        change = figure(
            _number(failure[change_field]),
            "pp",
            HEADLINE,
            f"{base}.failure.{change_field}",
            lower=_number(failure["lower"]),
            upper=_number(failure["upper"]),
            trials=pairs,
            note=None if every else SAMPLED_PAIRS,
        )
        rows.append(
            {
                **_labelled(_variant_key(entry), VARIANTS),
                "configuration": _labelled(key[0], CONFIGURATIONS),
                "funding": _labelled(key[1], FUNDING),
                "market": _labelled(key[2], MARKETS),
                "policy": _labelled(policy, POLICIES),
                "every_trial": every,
                "reference_incidence": reference,
                "variant_incidence": _arm_incidence(
                    context, entry, f"{base}.failure", "other", every=every
                ),
                "variant_economic_incidence": None
                if _number(_mapping(entry["economic_failure"])["other_rate"])
                == _number(failure["other_rate"])
                else _arm_incidence(
                    context, entry, f"{base}.economic_failure", "other", every=every
                ),
                "change": change,
                "p_value_adjusted": _p_value(context, HEADLINE, f"{base}.p_value_holm"),
                "pairs": _read(
                    context,
                    HEADLINE,
                    f"{base}.failure.{'n_pairs' if every else 'sampled_pairs'}",
                    "count",
                ),
            }
        )
    return rows


def _flat_by_variant(context: SiteContext) -> list[dict[str, object]]:
    """Funding points at which each policy fails on a flat market under each contract-term
    variant, reference fund."""
    rows: list[dict[str, object]] = []
    path = "payload.flat_path_failures.term_variants"
    for index, item in enumerate(_sequence(_at(context.load(HEADLINE), path))):
        entry = _mapping(item)
        base = f"{path}[{index}]"
        points = _int(entry["points"])
        rows.append(
            {
                **_labelled(_text(entry["variant"]), VARIANTS),
                "policy": _labelled(_text(entry["policy"]), POLICIES),
                "points": _read(context, HEADLINE, f"{base}.points", "count"),
                "failing": _read(context, HEADLINE, f"{base}.failing", "count", trials=points),
                "failing_economic": _read(
                    context, HEADLINE, f"{base}.failing_economic", "count", trials=points
                ),
            }
        )
    return rows


def funding(context: SiteContext) -> dict[str, object]:
    """The ``funding`` dataset: contract terms, funding regimes, the replayed flat-market
    ledger of the reference fund and the published drivers of failure."""
    timelines, mismatches = _timelines(context)
    return {
        "horizon": _horizon(context),
        "repo": _repo_terms(context),
        "standby": _standby_terms(context),
        "uncommitted": _uncommitted_terms(context),
        "sales": _sale_terms(context),
        "margin": _derivatives(
            context,
            _mapping(_report(context, REFERENCE).model_dump(mode="json")),
            _config_file(REFERENCE),
        ),
        "regimes": _regimes(context),
        "deadlines": [
            {"key": key, "label": label, "time": time} for key, (label, time) in DEADLINES.items()
        ],
        "obligation_kinds": _obligation_kinds(),
        "statuses": _choices(STATUSES),
        "policies": [
            {**_labelled(key, POLICIES), "description": POLICY_TEXT[key][0]} for key in POLICIES
        ],
        "timelines": timelines,
        "replay_mismatches": mismatches,
        "binding_obligations": _binding(context),
        "contract_terms": _contract_terms(context),
        "flat_by_variant": _flat_by_variant(context),
        "failure_definition": FAILURE_DEFINITION,
        "numerical_scale": NUMERICAL_DEFINITION,
        "optimising_disclosure": DISCLOSURE,
    }


# Collateral ---------------------------------------------------------------------------------


def _eligibility(context: SiteContext) -> list[dict[str, object]]:
    """Eligibility and haircut of every asset under each agreement, reference terms."""
    file = _config_file(REFERENCE)
    fund = _fund(context, REFERENCE)
    raw = _mapping(context.load(file))
    terms = fund.agreements[0].independent_amount
    buckets = _sequence(_at(raw, "agreements[0].independent_amount.treasury_valuation"))
    rows: list[dict[str, object]] = []
    for line in fund.treasuries:
        valuation = treasury_valuation_percentage(line, terms, fund.time.as_of)
        bucket = next(
            index
            for index, item in enumerate(buckets)
            if _number(_mapping(item)["percentage"]) == valuation
        )
        rows.append(
            {
                "asset": _labelled(line.line_id, ASSETS),
                "maturity_date": _date(line.maturity),
                "repo": True,
                "uncommitted": True,
                "standby_haircut": _read(context, file, "standby.treasury_haircut", "share"),
                "independent_amount_valuation": _read(
                    context,
                    file,
                    f"agreements[0].independent_amount.treasury_valuation[{bucket}].percentage",
                    "share",
                ),
                "variation_margin": False,
            }
        )
    rows.append(
        {
            "asset": _labelled("EQ", ASSETS),
            "maturity_date": None,
            "repo": False,
            "uncommitted": False,
            "standby_haircut": _read(context, file, "standby.equity_haircut", "share"),
            "independent_amount_valuation": None,
            "variation_margin": False,
        }
    )
    return rows


def _capacity(context: SiteContext, configuration: str) -> list[dict[str, object]]:
    """Haircut-adjusted lending value of the unencumbered holding of every asset at opening:
    its market value times one less the haircut, for repo and uncommitted borrowing under
    each funding regime's haircut and for the standby facility, before facility limits."""
    file = _config_file(configuration)
    report = _mapping(_report(context, configuration).model_dump(mode="json"))
    regimes = _sequence(_at(context.load(REGIME_FILE), "regimes"))
    raw = _mapping(context.load(file))
    rows: list[dict[str, object]] = []
    for index, item in enumerate(_sequence(report["inventory"])):
        line = _text(_mapping(item)["line_id"])
        free = _number(_mapping(item)["free"])
        if free is None:
            raise SiteError(f"{file}: no free holding of {line}")
        source = f"opening:inventory[{index}].free"
        standby_field = "standby.equity_haircut" if line == "EQ" else "standby.treasury_haircut"
        standby = _number(_at(raw, standby_field))
        if standby is None:
            raise SiteError(f"{file}: no standby haircut")
        repo: list[dict[str, object]] = []
        for position, regime in enumerate(_sequence(regimes)):
            haircut = _number(_mapping(regime)["repo_haircut"])
            if haircut is None:
                raise SiteError("a funding regime has no haircut")
            field = f"{source} x (1 - {REGIME_FILE}:regimes[{position}].repo_haircut)"
            repo.append(
                {
                    **_labelled(_text(_mapping(regime)["name"]), FUNDING),
                    "value": None
                    if line == "EQ"
                    else figure(free * (1.0 - haircut), "usd_m", file, field),
                }
            )
        rows.append(
            {
                "asset": _labelled(line, ASSETS),
                "free": _opening(report, file, f"inventory[{index}].free", "usd_m"),
                "repo_lending_value": repo,
                "standby_lending_value": figure(
                    free * (1.0 - standby), "usd_m", file, f"{source} x (1 - {standby_field})"
                ),
            }
        )
    return rows


def _pledges(context: SiteContext) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for configuration in CONFIGURATIONS:
        file = _config_file(configuration)
        report = _mapping(_report(context, configuration).model_dump(mode="json"))
        rows.append(
            {
                **_labelled(configuration, CONFIGURATIONS),
                "encumbrance": _encumbrance(context, report, file),
                "capacity": _capacity(context, configuration),
                "uncommitted_line": _read(context, file, "uncommitted.cap_headroom", "usd_m"),
                "standby_limit": _read(context, file, "standby.limit", "usd_m"),
                "equity_max_share": _read(
                    context, file, "standby.equity_max_share_of_drawn", "share"
                ),
            }
        )
    return rows


def _rule_contrasts(context: SiteContext) -> list[tuple[str, Mapping[str, Json]]]:
    """Policy contrasts on every trial, between two rule policies: path and value."""
    found: list[tuple[str, Mapping[str, Json]]] = []
    for item in _claims(context, DIFFERENCE_RECORD):
        value = _mapping(item.entry["value"])
        if value.get("factor") == "policy" and value.get("sampling") == "every path":
            found.append((f"{item.path}.value", value))
    return found


def _mean_index(items: Sequence[Json], outcome: str) -> int:
    return next(
        i
        for i, item in enumerate(items)
        if _mapping(item)["outcome"] == outcome and _mapping(item)["statistic"] == "mean"
    )


def _costs(context: SiteContext) -> dict[tuple[str, str, str, str], dict[str, object]]:
    """Mean funding and sale cost of each rule policy in each combination, read from the
    first policy contrast that holds it as an arm.

    Raises:
        SiteError: If two contrasts state a different mean for the same arm.
    """
    found: dict[tuple[str, str, str, str], tuple[float | None, dict[str, object]]] = {}
    for path, value in _rule_contrasts(context):
        continuous = _sequence(value["continuous"])
        index = _mean_index(continuous, "total_cost")
        entry = _mapping(continuous[index])
        for arm in ("base", "other"):
            parts = _cell_parts(_text(value[arm]))
            key = (parts["cfg"], _funding_key(parts["fund"]), parts["cov"], parts["policy"])
            mean = _number(entry[f"{arm}_value"])
            field = f"{path}.continuous[{index}].{arm}_value"
            if key in found:
                if found[key][0] != mean:
                    raise SiteError(f"two contrasts state a different mean cost for {key}")
                continue
            pairs = _int(entry["n_pairs"])
            found[key] = (
                mean,
                figure(None, "usd_m", DIFFERENCE_RECORD, field, status="not_applicable")
                if mean is None
                else _read(context, DIFFERENCE_RECORD, field, "usd_m", trials=pairs),
            )
    return {key: item for key, (_, item) in found.items()}


def _terminal_rows(context: SiteContext) -> list[dict[str, object]]:
    """Terminal free cash, gross and net of financing newly taken on the last day, and the
    mean funding and sale cost of each rule policy in every computed combination."""
    rows: list[dict[str, object]] = []
    cells = _resilience(context)
    costs = _costs(context)
    for key in _combinations(context):
        for policy in RULE_POLICIES:
            cell = cells.get((*key, policy))
            if cell is None:
                continue
            base = f"{cell.path}.terminal_liquidity"
            rows.append(
                {
                    "configuration": _labelled(key[0], CONFIGURATIONS),
                    "funding": _labelled(key[1], FUNDING),
                    "market": _labelled(key[2], MARKETS),
                    "policy": _labelled(policy, POLICIES),
                    "terminal_free_cash": _mean(context, HEADLINE, f"{base}.gross"),
                    "terminal_free_cash_net": _mean(
                        context, HEADLINE, f"{base}.net_of_last_day_financing"
                    ),
                    "total_cost": costs[(*key, policy)],
                    "terminal_free_cash_trials": _trials(context, HEADLINE, f"{base}.gross"),
                    "terminal_free_cash_net_trials": _trials(
                        context, HEADLINE, f"{base}.net_of_last_day_financing"
                    ),
                }
            )
    return rows


def _trials(context: SiteContext, file: str, path: str) -> dict[str, object]:
    """The number of trials a published mean is taken over, as a figure of its own; not
    applicable when the record publishes no mean there."""
    found = _at(context.load(file), path)
    if found is None or _mapping(found).get("n_paths") is None:
        return figure(None, "count", file, path, status="not_applicable", note=NO_SURVIVOR)
    return _read(context, file, f"{path}.n_paths", "count")


def _difference(file: str, base: str, entry: Mapping[str, Json], unit: str) -> dict[str, object]:
    """The paired difference of one outcome with its interval."""
    pairs = _int(entry["n_pairs"])
    value = _number(entry["difference"])
    if value is None:
        return figure(None, unit, file, f"{base}.difference", status="not_applicable")
    return figure(
        value,
        unit,
        file,
        f"{base}.difference",
        lower=_number(entry["lower"]),
        upper=_number(entry["upper"]),
        trials=pairs,
    )


def _arms(
    context: SiteContext,
    file: str,
    base: str,
    entry: Mapping[str, Json],
    pairs: int,
    unit: str,
) -> dict[str, object]:
    value = _number(entry["base_value"])
    trials = _read(context, file, f"{base}.n_pairs", "count")
    if value is None:
        status = figure(None, unit, file, f"{base}.base_value", status="not_applicable")
        return {"base": status, "other": status, "difference": status, "trials": trials}
    return {
        "base": _read(context, file, f"{base}.base_value", unit, trials=pairs),
        "other": _read(context, file, f"{base}.other_value", unit, trials=pairs),
        "difference": _difference(file, base, entry, unit),
        "trials": trials,
    }


def _differences(context: SiteContext) -> list[dict[str, object]]:
    """Paired differences between two rule policies on every trial: failure incidence,
    terminal free cash net of last-day financing and mean funding and sale cost; then the
    optimising policy against each rule policy on targeted samples, with both arms."""
    rows: list[dict[str, object]] = []
    for path, value in _rule_contrasts(context):
        base_cell = _cell_parts(_text(value["base"]))
        other_cell = _cell_parts(_text(value["other"]))
        binary = _sequence(value["binary"])
        index = next(i for i, b in enumerate(binary) if _mapping(b)["outcome"] == "failure")
        continuous = _sequence(value["continuous"])
        net = _mean_index(continuous, "terminal_free_cash_net")
        cost = _mean_index(continuous, "total_cost")
        rows.append(
            {
                "configuration": _labelled(base_cell["cfg"], CONFIGURATIONS),
                "funding": _labelled(_funding_key(base_cell["fund"]), FUNDING),
                "market": _labelled(base_cell["cov"], MARKETS),
                "base_policy": _labelled(base_cell["policy"], POLICIES),
                "other_policy": _labelled(other_cell["policy"], POLICIES),
                "sampled": False,
                "failure": _difference(
                    DIFFERENCE_RECORD, f"{path}.binary[{index}]", _mapping(binary[index]), "pp"
                ),
                "p_value_adjusted": _p_value(context, DIFFERENCE_RECORD, f"{path}.p_value_holm"),
                "terminal_free_cash_net": _difference(
                    DIFFERENCE_RECORD,
                    f"{path}.continuous[{net}]",
                    _mapping(continuous[net]),
                    "usd_m",
                ),
                "total_cost": _difference(
                    DIFFERENCE_RECORD,
                    f"{path}.continuous[{cost}]",
                    _mapping(continuous[cost]),
                    "usd_m",
                ),
            }
        )
    return rows


def _optimising_differences(context: SiteContext) -> list[dict[str, object]]:
    """The optimising policy against each rule policy on targeted paired samples: the rule
    policy's incidence on every trial, the optimising policy's weighted incidence and the
    design-weighted change, and both arms of terminal free cash and cost on the sample."""
    rows: list[dict[str, object]] = []
    cells = _resilience(context)
    for index, item in enumerate(_sequence(context.headline()["optimised_policy"])):
        entry = _mapping(item)
        if entry["sensitivity"] != "reference":
            continue
        base = f"payload.optimised_policy[{index}]"
        failure = _mapping(entry["failure"])
        pairs = _int(failure["sampled_pairs"])
        key = (
            _text(entry["configuration"]),
            _text(entry["funding"]),
            _text(entry["covariance"]),
        )
        arms: dict[str, object] = {}
        for name, field in (
            ("terminal_free_cash", "terminal_liquidity_gross"),
            ("terminal_free_cash_net", "terminal_liquidity_net"),
            ("total_cost", "total_cost"),
        ):
            found = _mapping(entry[field])
            arms[name] = _arms(
                context, HEADLINE, f"{base}.{field}", found, _int(found["n_pairs"]), "usd_m"
            )
        rows.append(
            {
                "configuration": _labelled(key[0], CONFIGURATIONS),
                "funding": _labelled(key[1], FUNDING),
                "market": _labelled(key[2], MARKETS),
                "base_policy": _labelled(_text(entry["base_policy"]), POLICIES),
                "other_policy": _labelled(_text(entry["other_policy"]), POLICIES),
                "failure": {
                    "base": _estimate(
                        context,
                        HEADLINE,
                        f"{cells[(*key, _text(entry['base_policy']))].path}.failure_incidence",
                    ),
                    "other": _arm_incidence(
                        context, entry, f"{base}.failure", "other", every=False
                    ),
                    "difference": figure(
                        _number(failure["change"]),
                        "pp",
                        HEADLINE,
                        f"{base}.failure.change",
                        lower=_number(failure["lower"]),
                        upper=_number(failure["upper"]),
                        trials=pairs,
                        note=SAMPLED_PAIRS,
                    ),
                },
                "p_value_adjusted": _p_value(context, HEADLINE, f"{base}.p_value_holm"),
                **arms,
                "disclosure": DISCLOSURE,
            }
        )
    return rows


def _flat_outcomes(context: SiteContext) -> list[dict[str, object]]:
    """Funding points (of 192) at which each policy fails on a flat market, by
    configuration."""
    rows: list[dict[str, object]] = []
    path = "payload.flat_path_failures.by_configuration_and_policy"
    entries = list(enumerate(_sequence(_at(context.load(HEADLINE), path))))
    order = {key: i for i, key in enumerate(CONFIGURATIONS)}
    ranks = {key: i for i, key in enumerate(POLICIES)}

    def rank(pair: tuple[int, Json]) -> tuple[int, int]:
        entry = _mapping(pair[1])
        return order[_text(entry["configuration"])], ranks[_text(entry["policy"])]

    for index, item in sorted(entries, key=rank):
        entry = _mapping(item)
        base = f"{path}[{index}]"
        points = _int(entry["points"])
        policy = _text(entry["policy"])
        row: dict[str, object] = {
            "configuration": _labelled(_text(entry["configuration"]), CONFIGURATIONS),
            "policy": _labelled(policy, POLICIES),
            "points": _read(context, HEADLINE, f"{base}.points", "count"),
            "failing": _read(context, HEADLINE, f"{base}.failing", "count", trials=points),
            "failing_economic": _read(
                context, HEADLINE, f"{base}.failing_economic", "count", trials=points
            ),
            "failing_numerical": _read(
                context, HEADLINE, f"{base}.failing_numerical", "count", trials=points
            ),
        }
        if policy == "rolling_horizon":
            row["disclosure"] = DISCLOSURE
        rows.append(row)
    return rows


def collateral(context: SiteContext) -> dict[str, object]:
    """The ``collateral`` dataset: eligibility, haircuts, lending value and pledges, what
    each policy does with collateral, and the published comparison of the policies."""
    return {
        "horizon": _horizon(context),
        "eligibility": _eligibility(context),
        "configurations": _pledges(context),
        "policies": [
            {
                **_labelled(key, POLICIES),
                "description": POLICY_TEXT[key][0],
                "collateral": POLICY_TEXT[key][1],
            }
            for key in POLICIES
        ],
        "common_rules": (
            "Every policy acts once a day at 10:30 on prior-close prices, repays only what the "
            "lender does not roll and releases collateral above 2% of a requirement."
        ),
        "terminal": _terminal_rows(context),
        "differences": _differences(context),
        "optimising": _optimising_differences(context),
        "flat_outcomes": _flat_outcomes(context),
        "funding_regimes": _choices(FUNDING),
        "markets": _choices(MARKETS),
        "conditioning": CONDITIONING,
        "optimising_disclosure": DISCLOSURE,
    }


DATASETS: Final[Mapping[str, Dataset]] = {
    "institution": institution,
    "funding": funding,
    "collateral": collateral,
}
"""Datasets built by this module."""

__all__ = [
    "CONFIGURATIONS",
    "DATASETS",
    "FUNDING",
    "MARKETS",
    "POLICIES",
    "collateral",
    "funding",
    "institution",
]
