"""Datasets of the stress and counterparty views.

Seven datasets, each read from the published records, the committed configurations and the
calibration parameters, and each kept small enough to load at once:

* ``stress``: the availability of every combination of fund, funding regime, market regime,
  market law and policy, with the plain reason of each combination not computed; for every
  computed combination its failure incidence (contractual, economically significant and
  numerical-scale, with exact intervals, or the one-sided bound where no failure was
  observed), survival through the horizon and minimum-headroom quantiles.
* ``stress-outcomes``: the same combinations' shortfall at failure, NAV outcomes, terminal
  liquidity and NAV at failure.
* ``stress-differences``: the paired policy differences and the market-law sensitivity.
* ``stress-scenarios``: the catalogue of deterministic market scenarios with each scenario's
  move, severity and timing, the number of failing scenarios by fund, funding point, standby
  limit and policy, and a few catalogue scenarios replayed for the day-by-day view.
* ``stress-catalogue``: the outcome of every catalogue scenario under every policy for the
  reference fund at the reference standby limit.
* ``counterparty``: the two dealer relationships of the reference configuration, the default
  model, defaults sampled, expected credit losses, the dependence measure on both books and
  the liquidity effect of a forced dealer default.
* ``counterparty-exposure``: exposure profiles by dealer, measure and close-out period.

Sources. A result cites the published record and the JSON path of the value. A contract
term cites the configuration file and its JSON path. A scenario's move cites the calibration
parameter file and the library definition it is built from (``scenario_library``, arithmetic
on the parameters). A count over published claims cites the claims it counts.

Replays. A replayed scenario runs a published catalogue cell again from its own key and is
exported only if its outcome (status, failure day, obligation class, party, position, unmet
amount, NAV at failure, minimum headroom, terminal free cash gross and net) equals the
published record exactly and its daily headroom reaches the published minimum; otherwise the
build stops. A replayed series cites the claim it replays with the field ``replay``.

Series. A day-indexed series is one item whose ``values`` hold one number a day (day 0 the
opening close), with the unit, status and source of a figure; ``null`` marks a day without a
value. Positional arrays (``byPolicy``, ``byDealer``, ``byCloseOut``, ``outcomes``) follow
the order of the dimension list the dataset declares beside them.

Display text. Every key carries a ``label`` in plain financial language; internal
identifiers stay in fields named ``key``. Amounts are USD millions; shares and rates are
fractions; a difference of two shares has unit ``pp`` and is also a fraction.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Final

from marginbound.calibration.parameters import (
    NODE_COMPONENTS,
    REFERENCE_NODE_COMPONENT,
    ParameterFile,
    read_parameters,
)
from marginbound.reporting.estimate import scenario_outcome
from marginbound.reporting.site import Dataset, SiteContext, SiteError, figure
from marginbound.stress.cells import Cell
from marginbound.stress.scenarios import (
    ScenarioDefinition,
    StudyResolver,
    node_moves,
    run_deterministic,
    scenario_library,
)
from marginbound.stress.summary import summary_array

Json = Any
"""A parsed JSON value of a published record."""

# Sources ----------------------------------------------------------------------------------

HEADLINE: Final = "data/study/headline/headline.json"
REGISTER: Final = "data/study/claim_register"
FAILURE: Final = f"{REGISTER}/failure_incidence.json"
SURVIVAL: Final = f"{REGISTER}/survival.json"
HEADROOM: Final = f"{REGISTER}/headroom.json"
SHORTFALL: Final = f"{REGISTER}/shortfall.json"
NAV: Final = f"{REGISTER}/nav.json"
TERMINAL: Final = f"{REGISTER}/terminal_liquidity.json"
SOLVENCY: Final = f"{REGISTER}/solvency_at_failure.json"
DIFFERENCES: Final = f"{REGISTER}/policy_difference.json"
SCENARIOS: Final = f"{REGISTER}/scenario_outcome.json"
CREDIT_LOSS: Final = f"{REGISTER}/expected_credit_loss.json"
EXPOSURE: Final = "data/study/exposure/exposure-eb435292d7e37f7b.json"
DEPENDENCE: Final = "data/study/dependence/dependence-eef8544a0bf7623f.json"
DEFAULT_EFFECT: Final = f"{REGISTER}/default_liquidity_effect.json"
TAIL_LAW: Final = f"{REGISTER}/tail_law_sensitivity.json"
REFERENCE_CONFIG: Final = "config/reference.json"
LATTICE: Final = "config/lattice.json"
PARAMETERS: Final = "data/calibration/parameters.json"
INTENSITY: Final = "data/calibration/intensity/scales/student_t-full.json"
INTENSITY_MANIFEST: Final = "data/calibration/intensity/manifest.json"
REPLAY: Final = "replay"
"""Field cited by a series read from a replay of a published case."""

# Labels -----------------------------------------------------------------------------------

FUNDS: Final[Mapping[str, str]] = {
    "lev14-cash10": "Reference fund (leverage 1.4x, cash buffer 10)",
    "lev24-cash10": "Leverage 2.4x",
    "lev44-cash10": "Leverage 4.4x",
    "lev64-cash10": "Leverage 6.4x",
    "lev14-cash5": "Cash buffer 5",
    "lev14-cash20": "Cash buffer 20",
}
"""Label of each fund configuration with results, in display order."""
REFERENCE: Final = "lev14-cash10"
"""Key of the reference fund."""
FUNDING: Final[Mapping[str, str]] = {
    "normal": "Normal funding",
    "tightened": "Tightened funding",
    "severe": "Severe funding",
}
"""Label of each stochastic funding regime."""
FUNDING_POINTS: Final[Mapping[str, str]] = {
    **FUNDING,
    "complete_withdrawal": "Overnight funding withdrawn",
}
"""Label of each named funding point of the scenario catalogue."""
MARKETS: Final[Mapping[str, str]] = {
    "full": "Full-sample market",
    "rate_stressed": "Rate-stressed market",
    "equity_stressed": "Equity-stressed market",
}
"""Label of each covariance regime."""
LAWS: Final[Mapping[str, str]] = {
    "student_t": "Fat-tailed moves",
    "gaussian": "Normal-distribution moves",
}
"""Label of each law of daily market moves."""
POLICIES: Final[Mapping[str, str]] = {
    "no_sales": "Never sells",
    "waterfall": "Waterfall",
    "buffer": "Buffer",
    "borrowed_buffer": "Borrowed buffer",
    "rolling_horizon": "Optimising",
}
"""Label of each decision policy."""
POLICY_DESCRIPTIONS: Final[Mapping[str, str]] = {
    "no_sales": (
        "Meets calls from free cash and free securities, then uncommitted borrowing, then "
        "the standby facility, and never sells assets."
    ),
    "waterfall": (
        "Pays as Never sells does and looks one business day ahead, selling free Treasuries "
        "shortest first, then pledged Treasuries, then equities within the daily limit to "
        "cover a projected shortfall."
    ),
    "buffer": (
        "Acts as Waterfall and also restores free cash to the opening level by selling, "
        "borrowing only what sales cannot cover in time."
    ),
    "borrowed_buffer": (
        "Acts as Buffer, but restores free cash by borrowing first and selling only what "
        "borrowing cannot cover."
    ),
    "rolling_horizon": (
        "Plans the next five business days at each decision and acts on the first, "
        "minimising unmet payments first, then keeping a cash buffer, then minimising costs."
    ),
}
"""One plain sentence on what each policy does, from the policy modules and the technical
report."""
RULE_POLICIES: Final = ("no_sales", "waterfall", "buffer", "borrowed_buffer")
STOCHASTIC_POLICIES: Final = (*RULE_POLICIES, "rolling_horizon")
DEALERS: Final[Mapping[str, str]] = {"dealer_a": "Dealer A", "dealer_b": "Dealer B"}
"""Label of each dealer."""
NETTING_SETS: Final[Mapping[str, str]] = {**DEALERS, "aggregate": "Both dealers"}
"""Label of each netting set and of the two together."""
PARTIES: Final[Mapping[str, str]] = {**DEALERS, "repo_lender": "Repo lender"}
"""Label of each party an obligation can be owed to."""
OBLIGATIONS: Final[Mapping[str, str]] = {
    "overnight_repo": "Overnight repo repayment",
    "incremental_borrowing": "Incremental borrowing repayment",
    "term_repo": "Term repo repayment",
    "standby_interest": "Standby facility interest",
    "standby_principal": "Standby facility repayment",
    "repo_pool_top_up": "Securities delivery to the repo pool",
    "standby_pool_top_up": "Securities delivery to the standby pool",
    "independent_amount_delivery": "Independent amount delivery",
    "repo_deficit_cash": "Cash call on the repo pool",
    "standby_deficit_cash": "Cash call on the standby pool",
    "independent_amount_deficit_cash": "Cash call on the independent amount",
    "variation_margin": "Variation margin payment",
    "close_out": "Close-out payment",
    "collateral_interest": "Collateral interest payment",
    "commitment_fee": "Standby commitment fee",
}
"""Label of each obligation class."""
STANDBY: Final[Mapping[float, str]] = {5.0: "Standby facility USD 5m", 0.0: "No standby facility"}
"""Label of each standby limit of the scenario catalogue; the first is the reference."""
WINDOWS: Final[Mapping[str, str]] = {
    "full": "the full sample, April 2018 to December 2025",
    "equity_stressed": "the equity-stressed window, February 2020 to February 2021",
    "rate_stressed": "the rate-stressed window, May 2022 to May 2023",
}
"""Plain wording of each calibration window of a historical scenario."""
DIRECTIONS: Final[Mapping[str, str]] = {
    "equity_rise": "Equity rise",
    "equity_fall": "Equity fall",
    "rate_fall": "Rate fall",
    "rate_rise": "Rate rise",
    "equity_rise_rate_fall": "Equity rise with rate fall",
}
"""Label of each direction of a catalogue scenario."""
PRESETS: Final[Mapping[str, str]] = {
    "low": "Low default intensity",
    "medium": "Medium default intensity",
    "high": "High default intensity",
}
"""Label of each default-intensity setting."""
PRESET_COMPARISONS: Final[Mapping[str, str]] = {
    "low": "Comparable with long-run default rates of A-rated issuers.",
    "medium": "Comparable with a credit spread near 120 bp at 40% recovery.",
    "high": "Comparable with a distressed dealer.",
}
"""Plain comparison of each default-intensity setting."""
DEPENDENCE_PRESET: Final = "medium"
"""Default-intensity setting at which the dependence measure is exported."""
BOOKS: Final[Mapping[str, str]] = {
    "reference": "Fund's book: short equity forwards and pay-fixed swaps",
    "right_way_control": "Mirror book: long equity forwards and receive-fixed swaps",
}
"""Label of each book of the dependence measure."""
BASES: Final[Mapping[str, str]] = {
    "collateralised": "After collateral",
    "uncollateralised": "Before collateral",
}
"""Label of each exposure basis."""
MEASURES: Final[Mapping[str, str]] = {
    "current": "Current exposure after collateral",
    "current_uncollateralised": "Current exposure before collateral",
    "close_out": "Exposure at close-out after collateral",
    "close_out_posted_collateral": "Posted collateral at risk at close-out",
    "close_out_replacement_cost": "Replacement cost at close-out",
    "close_out_uncollateralised": "Exposure at close-out before collateral",
}
"""Label of each exposure measure."""
INSTRUMENTS: Final[Mapping[str, str]] = {
    "equity_forward": "Equity index forward",
    "overnight_index_swap": "Five-year SOFR swap",
}
"""Label of each derivative instrument."""
POSITIONS: Final[Mapping[str, str]] = {
    "short": "Short",
    "long": "Long",
    "pay_fixed": "Pays fixed",
    "receive_fixed": "Receives fixed",
}
"""Label of each derivative position."""
LINES: Final[Mapping[str, str]] = {
    "T2": "Treasury note maturing 2027",
    "T5": "Treasury note maturing 2031",
    "T10": "Treasury note maturing 2035",
}
"""Label of each Treasury line that can be posted as independent amount."""
ESTIMATION: Final[Mapping[str, str]] = {
    "every_trial": "Every trial of the combination",
    "targeted_sample": "Targeted sample of trials, weighted to the full combination",
}
"""Label of each way a combination was estimated."""

# Plain text -------------------------------------------------------------------------------

DESIGN_REASON: Final = (
    "Outside the stress design: this combination of fund, funding and market conditions was "
    "not modelled, and no figure is filled in."
)
SAMPLED_REASON: Final = (
    "The optimising policy was modelled on a targeted sample of trials; this measure is "
    "shown only as a change against a rule policy on the same trials."
)
OPTIMISING_REASON: Final = (
    "The optimising policy was compared with the rule policies in four combinations only; "
    "no figure is filled in here."
)
LAW_REASON: Final = (
    "Normal-distribution moves were modelled for four combinations under three policies "
    "only; no figure is filled in here."
)
CURVE_REASON: Final = (
    "A day-by-day survival curve is not among the published results; survival is shown as "
    "the share surviving the 30 days and the mean days survived."
)
FAILURE_DAY_REASON: Final = (
    "A distribution of failure days is not among the published results for stress trials."
)
OPTIMISING_DISCLOSURE: Final = (
    "The optimising policy's planning counts known coupons and cash released earlier as "
    "inflows; the rule policies' projections do not."
)
NUMERICAL_SCALE: Final = (
    "A negligible failure leaves less than USD 1 unpaid; such a failure is still a "
    "contractual failure and is counted apart from economically significant failures."
)
CONDITIONING: Final = (
    "Every figure is modelled for one synthetic fund under stated assumptions and is "
    "conditional on the fund, funding regime, market regime and policy; funding regimes carry "
    "no probability."
)
LIQUIDITY_NOT_SOLVENCY: Final = (
    "A liquidity failure is a missed contractual payment or delivery; insolvency is NAV at or "
    "below zero, recorded separately."
)
NONE_OBSERVED: Final = "No failure observed; the upper end is the one-sided 95% bound."
REPLAYED: Final = (
    "Replayed from the published scenario; the outcome matches the published scenario exactly."
)
WEIGHTED: Final = "Weighted to the full combination from a targeted sample of trials."
WEIGHTED_ARM: Final = (
    "Weighted by the probability of the forced default day; events are failing trials."
)
UNDERFLOW: Final = "Smaller than the smallest number that can be stored: effectively zero."
NET_LIQUIDITY: Final = (
    "Net figures deduct uncommitted borrowing and standby draws newly taken on day 30."
)
HEADROOM_NOTE: Final = (
    "Minimum headroom is the lowest daily free cash less obligations overdue; on a failure, "
    "minus the unmet amount."
)

HORIZON: Final = 30
"""Business days of the horizon."""
REPLAYS: Final = (
    ("lev14-cash10", "severe", 5.0, "severity_6_equity_rise_rate_fall_r5"),
    ("lev14-cash10", "tightened", 0.0, None),
    ("lev64-cash10", "tightened", 5.0, None),
)
"""Catalogue scenarios replayed for the day-by-day view: fund, funding point, standby limit
and scenario name; None picks the first scenario of the catalogue at that fund, point and
limit whose policies do not all share one outcome."""
CATALOGUE_FUND: Final = REFERENCE
CATALOGUE_STANDBY: Final = 5.0
"""Fund and standby limit whose every catalogue outcome is exported one by one."""


# Helpers ----------------------------------------------------------------------------------


def _parts(key: str) -> dict[str, str]:
    """The ``name=value`` parts of a record key."""
    out: dict[str, str] = {}
    for part in key.split("|")[1:]:
        name, _, value = part.partition("=")
        out[name] = value
    return out


def _labelled(table: Mapping[str, str], key: str) -> dict[str, str]:
    """A key with its label.

    Raises:
        SiteError: If the key has no label.
    """
    if key not in table:
        raise SiteError(f"no label for {key!r}")
    return {"key": key, "label": table[key]}


def _choices(table: Mapping[str, str]) -> list[dict[str, str]]:
    """Every key of a table with its label, in table order."""
    return [{"key": key, "label": label} for key, label in table.items()]


def _named(row: dict[str, Any], *fields: str) -> dict[str, Any]:
    """The row with a ``label`` joining the labels of its labelled fields."""
    row["label"] = ", ".join(str(row[name]["label"]) for name in fields)
    return row


def _setting(beta: float) -> dict[str, str]:
    """A dependence setting as a labelled key."""
    text = "0" if beta == 0.0 else f"{beta:+g}"
    return {"key": f"{beta:g}", "label": f"Dependence setting {text}"}


def _number(value: object) -> float | None:
    """A finite float, or None for NaN, a missing value or an encoded NaN.

    Raises:
        SiteError: If the value is not a number.
    """
    if value is None or isinstance(value, dict):
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SiteError(f"expected a number, got {value!r}")
    number = float(value)
    return number if math.isfinite(number) else None


def _series(
    values: Sequence[float | None],
    unit: str,
    file: str,
    field_path: str,
    *,
    lower: Sequence[float | None] | None = None,
    upper: Sequence[float | None] | None = None,
    note: str | None = None,
) -> dict[str, object]:
    """A day-indexed series with the unit, status and source of a figure."""
    item = figure(None, unit, file, field_path, note=note)
    del item["value"]
    item["values"] = [_number(v) for v in values]
    if lower is not None:
        item["lower"] = [_number(v) for v in lower]
    if upper is not None:
        item["upper"] = [_number(v) for v in upper]
    return item


def _proportion(
    file: str, field_path: str, value: Json, *, unit: str = "share", none: str | None = None
) -> dict[str, object]:
    """A published proportion with its exact interval, events and trials; with no event,
    ``no_failure_observed`` with its one-sided bound."""
    if value is None:
        return figure(None, unit, file, field_path, status="not_applicable")
    events = int(value["events"])
    trials = int(value["trials"])
    if events == 0:
        return figure(
            0.0,
            unit,
            file,
            field_path,
            status="no_failure_observed",
            lower=0.0,
            upper=_number(value["upper"]),
            events=0,
            trials=trials,
            note=none,
        )
    return figure(
        _number(value["estimate"]),
        unit,
        file,
        field_path,
        lower=_number(value["lower"]),
        upper=_number(value["upper"]),
        events=events,
        trials=trials,
    )


def _mean(file: str, field_path: str, value: Json, unit: str = "usd_m") -> dict[str, object]:
    """A published mean with its interval and the trials it is taken over."""
    if value is None or _number(value.get("mean")) is None:
        return figure(None, unit, file, field_path, status="not_applicable")
    return figure(
        _number(value["mean"]),
        unit,
        file,
        field_path,
        lower=_number(value["mean_lower"]),
        upper=_number(value["mean_upper"]),
        trials=int(value["n_paths"]),
    )


def _quantile(file: str, field_path: str, value: Json, unit: str = "usd_m") -> dict[str, object]:
    """A published quantile with its distribution-free interval."""
    number = None if value is None else _number(value.get("value", value.get("estimate")))
    if number is None:
        return figure(None, unit, file, field_path, status="not_applicable")
    trials = value.get("n_paths")
    return figure(
        number,
        unit,
        file,
        field_path,
        lower=_number(value["lower"]),
        upper=_number(value["upper"]),
        trials=None if trials is None else int(trials),
    )


def _not_computed(file: str, field_path: str, unit: str, reason: str) -> dict[str, object]:
    """A figure the published records do not hold, with the plain reason."""
    return figure(None, unit, file, field_path, status="not_computed", note=reason)


def _adjusted(file: str, path: str, value: object) -> dict[str, object]:
    """A Holm-adjusted p-value; one that underflows double precision is stated as such."""
    if isinstance(value, str):
        return figure(None, "ratio", file, path, note=UNDERFLOW)
    return figure(_number(value), "ratio", file, path)


def _record(context: SiteContext, file: str) -> Json:
    """A published record or configuration as parsed JSON.

    Raises:
        SiteError: If it is not a JSON object.
    """
    record = context.load(file)
    if not isinstance(record, dict):
        raise SiteError(f"{file} is not a record")
    return record


class _Claims:
    """The claims of one claim-register file, by subject."""

    def __init__(self, context: SiteContext, file: str) -> None:
        self.file = file
        self.claims: list[Json] = _record(context, file)["payload"]["claims"]
        self._index = {claim["subject"]: i for i, claim in enumerate(self.claims)}

    def find(self, subject: str) -> tuple[str, Json]:
        """The field path and the claim of a subject.

        Raises:
            SiteError: If the register holds no claim of the subject.
        """
        if subject not in self._index:
            raise SiteError(f"{self.file} holds no claim of {subject}")
        i = self._index[subject]
        return f"payload.claims[{i}].value", self.claims[i]

    def reported(self, subject: str) -> tuple[str, Json] | None:
        """The field path and value of a reported claim, or None if it is not reported."""
        path, claim = self.find(subject)
        return (path, claim["value"]) if claim["status"] == "reported" else None


def _claims(context: SiteContext, file: str) -> _Claims:
    """The claim-register file, read once per build."""
    key = f"claims:{file}"
    cache = context._cache
    if key not in cache:
        cache[key] = _Claims(context, file)
    found = cache[key]
    if not isinstance(found, _Claims):
        raise SiteError(f"cache entry {key} is not a claim register")
    return found


def _headline(context: SiteContext, section: str) -> Json:
    """A section of the headline record's payload."""
    return context.headline()[section]


# Stress: combinations ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class _Cell:
    """A stochastic combination with a published failure incidence."""

    subject: str
    fund: str
    funding: str
    market: str
    law: str
    policy: str

    @property
    def key(self) -> str:
        """Selection key."""
        return "|".join((self.fund, self.funding, self.market, self.law, self.policy))

    @property
    def label(self) -> str:
        """Display label of the combination."""
        return ", ".join(
            (
                FUNDS[self.fund],
                FUNDING[self.funding],
                MARKETS[self.market],
                LAWS[self.law],
                POLICIES[self.policy],
            )
        )

    def dimensions(self) -> dict[str, object]:
        """The labelled dimensions."""
        return {
            "fund": _labelled(FUNDS, self.fund),
            "funding": _labelled(FUNDING, self.funding),
            "market": _labelled(MARKETS, self.market),
            "law": _labelled(LAWS, self.law),
            "policy": _labelled(POLICIES, self.policy),
        }


def _is_main(parts: Mapping[str, str]) -> bool:
    """True for a stochastic cell at a funding regime, the reference terms, standby limit and
    sensitivity, with no dealer default."""
    return (
        parts.get("fund", "").startswith("regime:")
        and parts.get("standby") == "5.0"
        and parts.get("shock") == "none"
        and parts.get("terms") == "reference"
        and parts.get("default") == "none"
        and parts.get("sens") == "reference"
    )


def _cells(context: SiteContext) -> list[_Cell]:
    """Every stochastic combination with a published failure incidence, in display order."""
    found: list[_Cell] = []
    for claim in _claims(context, FAILURE).claims:
        subject = claim["subject"]
        if not subject.startswith("cell/") or claim["status"] != "reported":
            continue
        parts = _parts(subject)
        if not _is_main(parts):
            continue
        funding = parts["fund"].removeprefix("regime:")
        found.append(
            _Cell(subject, parts["cfg"], funding, parts["cov"], parts["law"], parts["policy"])
        )
    return sorted(
        found,
        key=lambda c: (
            list(FUNDS).index(c.fund),
            list(FUNDING).index(c.funding),
            list(MARKETS).index(c.market),
            list(LAWS).index(c.law),
            list(POLICIES).index(c.policy),
        ),
    )


def _weighted(file: str, field_path: str, value: Json) -> dict[str, object]:
    """A design-weighted incidence of a targeted sample; with no failing trial,
    ``no_failure_observed`` with the published one-sided bound."""
    if int(value["events"]) == 0:
        return figure(
            0.0,
            "share",
            file,
            field_path,
            status="no_failure_observed",
            lower=0.0,
            upper=_number(value["upper"]),
            events=0,
            trials=int(value["included"]),
            note=WEIGHTED,
        )
    return figure(
        _number(value["estimate"]),
        "share",
        file,
        field_path,
        lower=_number(value["lower"]),
        upper=_number(value["upper"]),
        events=int(value["events"]),
        trials=int(value["included"]),
        note=WEIGHTED,
    )


def _estimation(context: SiteContext, cell: _Cell) -> str:
    _, claim = _claims(context, FAILURE).find(cell.subject)
    return "targeted_sample" if "weighted_incidence" in claim["value"] else "every_trial"


def _failure(context: SiteContext, cell: _Cell) -> dict[str, object]:
    """Failure incidence of a combination, with the trials it rests on."""
    path, claim = _claims(context, FAILURE).find(cell.subject)
    value = claim["value"]
    counts = value["counts"]
    out: dict[str, object] = {
        "trials": figure(int(counts["paths"]), "count", FAILURE, f"{path}.counts.paths"),
        "computational": figure(
            int(counts["computational"]), "count", FAILURE, f"{path}.counts.computational"
        ),
    }
    if "weighted_incidence" in value:
        weighted = value["weighted_incidence"]
        out["population"] = figure(
            int(value["sampled"]["design"]["population"]),
            "count",
            FAILURE,
            f"{path}.sampled.design.population",
        )
        for name in ("contractual", "economic", "numerical"):
            out[name] = (
                _weighted(FAILURE, f"{path}.weighted_incidence.{name}", weighted[name])
                if name in weighted
                else _not_computed(FAILURE, f"{path}.weighted_incidence", "share", SAMPLED_REASON)
            )
        return out
    for name in ("contractual", "economic", "numerical"):
        out[name] = _proportion(FAILURE, f"{path}.{name}", value[name], none=NONE_OBSERVED)
    return out


def _stress_cell(context: SiteContext, cell: _Cell, resilience: Mapping[str, int]) -> Json:
    """Failure incidence, survival and minimum headroom of one computed combination."""
    estimation = _estimation(context, cell)
    out: dict[str, Any] = {
        "key": cell.key,
        **cell.dimensions(),
        "estimation": _labelled(ESTIMATION, estimation),
        "failure": _failure(context, cell),
    }
    out["label"] = cell.label
    survival = _claims(context, SURVIVAL).reported(cell.subject)
    headroom = _claims(context, HEADROOM).reported(cell.subject)
    if survival is None or headroom is None:
        spath, _ = _claims(context, SURVIVAL).find(cell.subject)
        hpath, _ = _claims(context, HEADROOM).find(cell.subject)
        out["survival"] = {
            "atHorizon": _not_computed(SURVIVAL, spath, "share", SAMPLED_REASON),
            "meanDays": _not_computed(SURVIVAL, spath, "days", SAMPLED_REASON),
        }
        out["headroom"] = {
            name: _not_computed(HEADROOM, hpath, "usd_m", SAMPLED_REASON)
            for name in ("mean", "median", "q05", "q01")
        }
        return out
    spath, s = survival
    trials = int(s["counts"]["financial"])
    out["survival"] = {
        "atHorizon": figure(
            _number(s["survival_at_horizon"]),
            "share",
            SURVIVAL,
            f"{spath}.survival_at_horizon",
            lower=_number(s["survival_at_horizon_lower"]),
            upper=_number(s["survival_at_horizon_upper"]),
            trials=trials,
        ),
        "meanDays": figure(
            _number(s["rmst"]),
            "days",
            SURVIVAL,
            f"{spath}.rmst",
            lower=_number(s["rmst_lower"]),
            upper=_number(s["rmst_upper"]),
            trials=trials,
        ),
    }
    hpath, h = headroom
    if cell.subject in resilience:
        i = resilience[cell.subject]
        entry = _headline(context, "resilience")[i]
        q05 = _quantile(
            HEADLINE, f"payload.resilience[{i}].min_headroom_q05", entry["min_headroom_q05"]
        )
    else:
        q05 = _not_computed(
            HEADROOM,
            hpath,
            "usd_m",
            "The 5th percentile level is published for fat-tailed moves only.",
        )
    out["headroom"] = {
        "mean": _mean(HEADROOM, f"{hpath}.mean", h["mean"]),
        "median": _quantile(HEADROOM, f"{hpath}.median", h["median"]),
        "q05": q05,
        "q01": _quantile(HEADROOM, f"{hpath}.quantile_1pct", h["quantile_1pct"]),
    }
    return out


def _design_combinations(context: SiteContext) -> set[tuple[str, str, str]]:
    """Fund, funding and market of every combination the register states as not computed by
    design."""
    out: set[tuple[str, str, str]] = set()
    for claim in _claims(context, FAILURE).claims:
        if claim["subject"].startswith("resilience|") and claim["by_design"]:
            parts = _parts(claim["subject"])
            out.add((parts["cfg"], parts["fund"].removeprefix("regime:"), parts["cov"]))
    return out


def _availability(context: SiteContext, cells: Sequence[_Cell]) -> list[Json]:
    """Every fund, funding and market combination of the stress design, with each policy's
    status under each market law and the plain reason of what is not computed."""
    computed = {cell.key: cell for cell in cells}
    design = _design_combinations(context)
    rows: list[Json] = []
    for fund in FUNDS:
        for funding in FUNDING:
            for market in MARKETS:
                prefix = (fund, funding, market)
                fat = [computed.get("|".join((*prefix, "student_t", p))) for p in POLICIES]
                normal = [computed.get("|".join((*prefix, "gaussian", p))) for p in POLICIES]
                row: dict[str, Any] = {
                    "key": "|".join(prefix),
                    "fund": _labelled(FUNDS, fund),
                    "funding": _labelled(FUNDING, funding),
                    "market": _labelled(MARKETS, market),
                }
                _named(row, "fund", "funding", "market")
                if not any(fat):
                    if prefix not in design:
                        raise SiteError(f"{prefix} is neither computed nor stated not computed")
                    row["status"] = "not_computed"
                    row["reason"] = DESIGN_REASON
                    rows.append(row)
                    continue
                row["status"] = "computed"
                row["policies"] = [
                    _policy_status(context, p, c, OPTIMISING_REASON)
                    for p, c in zip(POLICIES, fat, strict=True)
                ]
                if any(normal):
                    row["normalMoves"] = [
                        _policy_status(context, p, c, LAW_REASON)
                        for p, c in zip(POLICIES, normal, strict=True)
                    ]
                else:
                    row["normalMovesReason"] = LAW_REASON
                rows.append(row)
    return rows


def _policy_status(context: SiteContext, policy: str, cell: _Cell | None, reason: str) -> Json:
    """Status of one policy in a combination."""
    if cell is None:
        return {**_labelled(POLICIES, policy), "status": "not_computed", "reason": reason}
    return {
        **_labelled(POLICIES, policy),
        "status": "computed",
        "estimation": _labelled(ESTIMATION, _estimation(context, cell)),
    }


def build_stress(context: SiteContext) -> Mapping[str, object]:
    """Dataset ``stress``."""
    cells = _cells(context)
    resilience = {entry["cell"]: i for i, entry in enumerate(_headline(context, "resilience"))}
    return {
        "horizonDays": figure(HORIZON, "days", REFERENCE_CONFIG, "time"),
        "funds": _choices(FUNDS),
        "funding": _choices(FUNDING),
        "markets": _choices(MARKETS),
        "laws": _choices(LAWS),
        "policies": [
            {"key": key, "label": label, "description": POLICY_DESCRIPTIONS[key]}
            for key, label in POLICIES.items()
        ],
        "notes": {
            "conditioning": CONDITIONING,
            "liquidityNotSolvency": LIQUIDITY_NOT_SOLVENCY,
            "numericalScale": NUMERICAL_SCALE,
            "optimising": OPTIMISING_DISCLOSURE,
            "headroom": HEADROOM_NOTE,
        },
        "survivalCurve": _not_computed(SURVIVAL, "payload.claims", "share", CURVE_REASON),
        "failureDays": _not_computed(SURVIVAL, "payload.claims", "days", FAILURE_DAY_REASON),
        "availability": _availability(context, cells),
        "cells": [_stress_cell(context, cell, resilience) for cell in cells],
    }


# Stress: outcomes, differences, market law ------------------------------------------------


def _outcome_cell(context: SiteContext, cell: _Cell) -> Json:
    """Shortfall, NAV, terminal liquidity and solvency at failure of one combination."""
    out: dict[str, Any] = {"key": cell.key, "label": cell.label}
    found = {
        file: _claims(context, file).reported(cell.subject)
        for file in (SHORTFALL, NAV, TERMINAL, SOLVENCY)
    }
    shortfall, nav, terminal, solvency = (found[f] for f in (SHORTFALL, NAV, TERMINAL, SOLVENCY))
    if shortfall is None or nav is None or terminal is None or solvency is None:
        out["status"] = "not_computed"
        out["reason"] = SAMPLED_REASON
        return out
    out["status"] = "computed"
    spath, s = shortfall
    cause = s["leading_cause"]
    out["shortfall"] = {
        "meanShare": _mean(SHORTFALL, f"{spath}.share_mean", s["share_mean"], "share"),
        "medianShare": _quantile(SHORTFALL, f"{spath}.share_median", s["share_median"], "share"),
        "leadingCause": None
        if cause is None
        else {
            "obligation": _labelled(OBLIGATIONS, cause["obligation_class"]),
            "party": _labelled(PARTIES, cause["counterparty"]),
            "share": _proportion(SHORTFALL, f"{spath}.leading_cause.share", cause["share"]),
        },
    }
    npath, n = nav
    out["nav"] = {
        "insolvency": _proportion(NAV, f"{npath}.insolvency", n["insolvency"]),
        "drawdownMedian": _quantile(
            NAV, f"{npath}.drawdown_share_median", n["drawdown_share_median"], "share"
        ),
        "drawdown99": _quantile(
            NAV, f"{npath}.drawdown_share_99pct", n["drawdown_share_99pct"], "share"
        ),
        "horizonNavSurvivors": _mean(
            NAV, f"{npath}.horizon_nav_survivors", n["horizon_nav_survivors"]
        ),
    }
    tpath, t = terminal
    out["terminalLiquidity"] = {
        "gross": _mean(TERMINAL, f"{tpath}.gross", t["gross"]),
        "net": _mean(TERMINAL, f"{tpath}.net", t["net"]),
        "withNewFinancing": _proportion(
            TERMINAL, f"{tpath}.with_new_financing", t["with_new_financing"]
        ),
    }
    vpath, v = solvency
    out["solvencyAtFailure"] = {
        "positiveNavShare": _proportion(
            SOLVENCY, f"{vpath}.positive_nav_share", v["positive_nav_share"]
        ),
        "navRatioMedian": _quantile(SOLVENCY, f"{vpath}.ratio_median", v["ratio_median"], "ratio"),
    }
    return out


def _change(file: str, path: str, value: Json, *, weighted: bool) -> dict[str, object]:
    """A paired difference in failure incidence, other policy less base policy."""
    if weighted:
        return figure(
            _number(value["change"]),
            "pp",
            file,
            f"{path}.change",
            lower=_number(value["lower"]),
            upper=_number(value["upper"]),
            trials=int(value["sampled_pairs"]),
            note=WEIGHTED,
        )
    return figure(
        _number(value["difference"]),
        "pp",
        file,
        f"{path}.difference",
        lower=_number(value["lower"]),
        upper=_number(value["upper"]),
        trials=int(value["n_pairs"]),
    )


def _headroom_change(file: str, path: str, value: Json) -> dict[str, object]:
    """A paired difference in mean minimum headroom, other policy less base policy."""
    return figure(
        _number(value["difference"]),
        "usd_m",
        file,
        f"{path}.difference",
        lower=_number(value["lower"]),
        upper=_number(value["upper"]),
        trials=int(value["n_pairs"]),
    )


def _pair(
    fund: str, funding: str, market: str, law: str, base: str, other: str, estimation: str
) -> dict[str, object]:
    """Labelled dimensions of a paired comparison."""
    label = ", ".join((FUNDS[fund], FUNDING[funding], MARKETS[market], LAWS[law]))
    return {
        "key": "|".join((fund, funding, market, law, base, other)),
        "label": f"{label}: {POLICIES[other]} against {POLICIES[base]}",
        "fund": _labelled(FUNDS, fund),
        "funding": _labelled(FUNDING, funding),
        "market": _labelled(MARKETS, market),
        "law": _labelled(LAWS, law),
        "basePolicy": _labelled(POLICIES, base),
        "otherPolicy": _labelled(POLICIES, other),
        "estimation": _labelled(ESTIMATION, estimation),
    }


def _differences(context: SiteContext) -> list[Json]:
    """Paired policy differences: every pair of rule policies on identical trials, and the
    optimising policy against each rule policy on its targeted samples."""
    rows: list[Json] = []
    for i, claim in enumerate(_claims(context, DIFFERENCES).claims):
        value = claim["value"]
        if claim["status"] != "reported" or "base" not in value:
            continue
        if value["sampling"] != "every path":
            continue
        base, other = _parts(value["base"]), _parts(value["other"])
        if not (_is_main(base) and _is_main(other)):
            continue
        path = f"payload.claims[{i}].value"
        binary = {item["outcome"]: j for j, item in enumerate(value["binary"])}
        m = next(
            j
            for j, item in enumerate(value["continuous"])
            if item["outcome"] == "min_headroom" and item["statistic"] == "mean"
        )
        j, k = binary["failure"], binary["economic_failure"]
        funding = base["fund"].removeprefix("regime:")
        rows.append(
            {
                **_pair(
                    base["cfg"],
                    funding,
                    base["cov"],
                    base["law"],
                    base["policy"],
                    other["policy"],
                    "every_trial",
                ),
                "failure": _change(
                    DIFFERENCES, f"{path}.binary[{j}]", value["binary"][j], weighted=False
                ),
                "economicFailure": _change(
                    DIFFERENCES, f"{path}.binary[{k}]", value["binary"][k], weighted=False
                ),
                "headroomMean": _headroom_change(
                    DIFFERENCES, f"{path}.continuous[{m}]", value["continuous"][m]
                ),
                "adjustedP": _adjusted(DIFFERENCES, f"{path}.p_value_holm", value["p_value_holm"]),
                "precisionTargetMet": value["binary"][j]["precision"]["target_met"],
                "disclosure": None,
            }
        )
    for i, entry in enumerate(_headline(context, "optimised_policy")):
        if entry["sensitivity"] != "reference" or entry["status"] != "reported":
            continue
        path = f"payload.optimised_policy[{i}]"
        rows.append(
            {
                **_pair(
                    entry["configuration"],
                    entry["funding"],
                    entry["covariance"],
                    "student_t",
                    entry["base_policy"],
                    entry["other_policy"],
                    "targeted_sample",
                ),
                "failure": _change(HEADLINE, f"{path}.failure", entry["failure"], weighted=True),
                "economicFailure": _change(
                    HEADLINE, f"{path}.economic_failure", entry["economic_failure"], weighted=True
                ),
                "headroomMean": _headroom_change(
                    HEADLINE, f"{path}.min_headroom", entry["min_headroom"]
                ),
                "adjustedP": _adjusted(HEADLINE, f"{path}.p_value_holm", entry["p_value_holm"]),
                "precisionTargetMet": entry["failure"]["precision"]["target_met"],
                "disclosure": OPTIMISING_DISCLOSURE,
            }
        )
    return rows


def _law_arm(path: str, failure: Json, arm_path: str, arm: Json, side: str) -> dict[str, object]:
    """Failure incidence of one side of a comparison of daily-move distributions on the same
    trials; with no failing trial, ``no_failure_observed`` with the one-sided 95% bound the
    claim register publishes for that trial count."""
    events = int(failure[f"{side}_only"]) + int(failure["both"])
    n = int(failure["n_pairs"])
    if events == 0:
        return figure(
            0.0,
            "share",
            TAIL_LAW,
            f"{arm_path}.{side}_rate",
            status="no_failure_observed",
            lower=0.0,
            upper=_number(arm["resolution_bound"]),
            events=0,
            trials=n,
            note=NONE_OBSERVED,
        )
    return figure(
        _number(failure[f"{side}_rate"]),
        "share",
        HEADLINE,
        f"{path}.failure.{side}_rate",
        events=events,
        trials=n,
    )


def _law_sensitivity(context: SiteContext) -> list[Json]:
    """Failure incidence under fat-tailed against normal-distribution moves on the same
    trials, and the waterfall against the buffer under normal-distribution moves."""
    rows: list[Json] = []
    register = _claims(context, TAIL_LAW)
    for i, entry in enumerate(_headline(context, "tail_law")):
        if entry["status"] != "reported":
            continue
        path = f"payload.tail_law[{i}]"
        failure = entry["failure"]
        n = int(failure["n_pairs"])
        claim_path, claim = register.find(entry["contrast"])
        j = next(
            j for j, item in enumerate(claim["value"]["binary"]) if item["outcome"] == "failure"
        )
        arm_path, arm = f"{claim_path}.binary[{j}]", claim["value"]["binary"][j]
        if (arm["base_rate"], arm["other_rate"], int(arm["n_pairs"])) != (
            failure["base_rate"],
            failure["other_rate"],
            n,
        ):
            raise SiteError(f"{entry['contrast']}: the register and the headline differ")
        rows.append(
            {
                "key": "|".join(
                    (
                        entry["configuration"],
                        entry["funding"],
                        entry["covariance"],
                        entry["base_law"],
                        entry["base_policy"],
                        entry["other_law"],
                        entry["other_policy"],
                    )
                ),
                "label": (
                    f"{FUNDS[entry['configuration']]}, {FUNDING[entry['funding']]}, "
                    f"{MARKETS[entry['covariance']]}: {POLICIES[entry['other_policy']]} with "
                    f"{LAWS[entry['other_law']].lower()} against "
                    f"{POLICIES[entry['base_policy']]} with {LAWS[entry['base_law']].lower()}"
                ),
                "fund": _labelled(FUNDS, entry["configuration"]),
                "funding": _labelled(FUNDING, entry["funding"]),
                "market": _labelled(MARKETS, entry["covariance"]),
                "baseLaw": _labelled(LAWS, entry["base_law"]),
                "otherLaw": _labelled(LAWS, entry["other_law"]),
                "basePolicy": _labelled(POLICIES, entry["base_policy"]),
                "otherPolicy": _labelled(POLICIES, entry["other_policy"]),
                "base": _law_arm(path, failure, arm_path, arm, "base"),
                "other": _law_arm(path, failure, arm_path, arm, "other"),
                "failure": _change(HEADLINE, f"{path}.failure", failure, weighted=False),
                "adjustedP": _adjusted(HEADLINE, f"{path}.p_value_holm", entry["p_value_holm"]),
            }
        )
    return rows


def build_stress_outcomes(context: SiteContext) -> Mapping[str, object]:
    """Dataset ``stress-outcomes``."""
    return {
        "notes": {
            "shortfall": "Unmet amount at failure as a share of opening NAV of USD 100m.",
            "solvency": LIQUIDITY_NOT_SOLVENCY,
            "terminal": NET_LIQUIDITY,
        },
        "cells": [_outcome_cell(context, cell) for cell in _cells(context)],
    }


def build_stress_differences(context: SiteContext) -> Mapping[str, object]:
    """Dataset ``stress-differences``."""
    return {
        "notes": {
            "differences": (
                "Each difference is the other policy less the base policy on the same trials; "
                "intervals are 95% and not jointly valid across the comparisons shown together."
            ),
            "law": (
                "Each comparison uses the same trials with fat-tailed and with "
                "normal-distribution daily moves."
            ),
            "optimising": OPTIMISING_DISCLOSURE,
        },
        "differences": _differences(context),
        "lawSensitivity": _law_sensitivity(context),
    }


# Stress: scenario catalogue ---------------------------------------------------------------


def _named_points(context: SiteContext) -> dict[str, str]:
    """Funding-point name of the lattice key of each named point."""
    out: dict[str, str] = {}
    for point in _record(context, LATTICE)["named_points"]:
        key = (
            f"lattice:rho={float(point['overnight_rollover'])!r}"
            f":h={float(point['repo_haircut'])!r}"
            f":k={float(point['uncommitted_availability'])!r}"
            f":renew={int(bool(point['term_renewal']))}"
            f":m={float(point['ia_multiplier'])!r}"
        )
        out[key] = point["name"]
    return out


@dataclasses.dataclass(frozen=True, slots=True)
class _Library:
    """The scenario library by shock key, built from the calibration parameters."""

    parameters: ParameterFile
    by_shock: Mapping[str, tuple[ScenarioDefinition, ...]]

    def label(self, shock: str) -> dict[str, str]:
        """The shock as a labelled key."""
        return {"key": shock, "label": _scenario_label(self.by_shock[shock][0])}


def _library(context: SiteContext) -> _Library:
    parameters = read_parameters(context.root / PARAMETERS)
    by_shock: dict[str, list[ScenarioDefinition]] = {}
    for definition in scenario_library(parameters):
        by_shock.setdefault(definition.shock.key, []).append(definition)
    return _Library(parameters, {key: tuple(value) for key, value in by_shock.items()})


def _scenario_label(definition: ScenarioDefinition) -> str:
    direction = DIRECTIONS[definition.direction]
    if definition.kind == "historical":
        window = WINDOWS[definition.window or "full"].split(",")[0]
        return f"{direction}, largest one-day move of {window}"
    days = definition.shock.ramp_days
    span = "one day" if days == 1 else f"{days} days"
    return f"{direction}, severity {definition.severity:g}, over {span}"


def _scenario_description(definition: ScenarioDefinition) -> str:
    direction = DIRECTIONS[definition.direction].lower()
    article = "An" if direction[0] in "aeiou" else "A"
    onset = definition.shock.onset_day
    if definition.kind == "historical":
        window = WINDOWS[definition.window or "full"]
        return (
            f"{article} {direction} equal to the largest one-day moves of {window}, applied "
            f"on day {onset} and then held."
        )
    days = definition.shock.ramp_days
    spread = "on one day" if days == 1 else f"evenly over {days} business days"
    return (
        f"{article} {direction} of severity {definition.severity:g}, applied {spread} from "
        f"day {onset} and then held."
    )


def _catalogue_scenarios(library: _Library) -> list[Json]:
    """Every distinct scenario with its move, severity and timing."""
    node = NODE_COMPONENTS.index(REFERENCE_NODE_COMPONENT)
    rows: list[Json] = []
    for key, definitions in library.by_shock.items():
        first = definitions[0]
        shock = first.shock
        root = f"scenario library {first.name}"
        rows.append(
            {
                **library.label(key),
                "description": _scenario_description(first),
                "sameMoveAs": [_scenario_label(d) for d in definitions[1:]],
                "direction": _labelled(DIRECTIONS, first.direction),
                "historical": first.kind == "historical",
                "equityMove": figure(
                    math.expm1(shock.moves[3]),
                    "share",
                    PARAMETERS,
                    f"{root}: equity move, exp(moves[3]) less one",
                ),
                "fiveYearRateMove": figure(
                    float(node_moves(library.parameters, shock)[node]),
                    "rate",
                    PARAMETERS,
                    f"{root}: 5-year zero-rate move from moves[0:3]",
                ),
                "severity": figure(first.severity, "severity", PARAMETERS, f"{root}: severity"),
                "rampDays": figure(shock.ramp_days, "days", PARAMETERS, f"{root}: ramp_days"),
                "onsetDay": figure(shock.onset_day, "days", PARAMETERS, f"{root}: onset_day"),
            }
        )
    return rows


@dataclasses.dataclass(frozen=True, slots=True)
class _Outcome:
    """A published catalogue outcome."""

    index: int
    fund: str
    point: str
    standby: float
    shock: str
    policy: str
    key: str
    outcome: Json


def _catalogue_outcomes(context: SiteContext, library: _Library) -> list[_Outcome]:
    """Every published catalogue outcome.

    Raises:
        SiteError: If a published shock is not in the library or a point is not named.
    """
    points = _named_points(context)
    out: list[_Outcome] = []
    for i, claim in enumerate(_claims(context, SCENARIOS).claims):
        value = claim["value"]
        if claim["status"] != "reported" or "context" not in value:
            continue
        ctx = value["context"]
        if ctx["shock"] not in library.by_shock:
            raise SiteError(f"published shock {ctx['shock']} is not in the scenario library")
        if ctx["funding"] not in points:
            raise SiteError(f"funding point {ctx['funding']} is not a named point")
        out.append(
            _Outcome(
                i,
                ctx["configuration"],
                points[ctx["funding"]],
                float(ctx["standby_limit"]),
                ctx["shock"],
                ctx["policy"],
                ctx["key"],
                value["outcome"],
            )
        )
    return out


def _outcome_item(o: _Outcome) -> Json:
    """Outcome of one scenario under one policy."""
    path = f"payload.claims[{o.index}].value.outcome"
    outcome = o.outcome
    failed = bool(outcome["failed"])
    item: dict[str, Any] = {
        "failed": failed,
        "minHeadroom": figure(
            _number(outcome["min_headroom"]), "usd_m", SCENARIOS, f"{path}.min_headroom"
        ),
    }
    if failed:
        item["failureDay"] = figure(
            int(outcome["failure_day"]), "days", SCENARIOS, f"{path}.failure_day"
        )
        item["obligation"] = _labelled(OBLIGATIONS, outcome["obligation_class"])
        item["party"] = _labelled(PARTIES, outcome["counterparty"])
        item["numericalScale"] = bool(outcome["numerical"])
    return item


def _replay(resolver: StudyResolver, outcome: _Outcome) -> Json:
    """Day-by-day liquidity of a published catalogue cell, replayed through the engine.

    Raises:
        SiteError: If the replayed outcome differs from the published record in any field.
    """
    run = run_deterministic(resolver, Cell.from_key(outcome.key))
    replayed = scenario_outcome(summary_array([run.summary]))
    for name, published in outcome.outcome.items():
        mine = getattr(replayed, name)
        if isinstance(published, dict):
            if not (isinstance(mine, float) and math.isnan(mine)):
                raise SiteError(f"replay of {outcome.key}: {name} {mine!r} is not NaN")
        elif mine != published:
            raise SiteError(f"replay of {outcome.key}: {name} {mine!r} != {published!r}")
    record = run.record
    failure = record.failure
    amounts = {item.obligation.identifier: item.obligation.amount for item in record.obligations}
    opening_cash = float(resolver.configuration(run.cell).opening_cash)
    free_cash: list[float | None] = [opening_cash]
    headroom: list[float | None] = [opening_cash]
    nav: list[float | None] = [run.opening_nav]
    for daily in record.daily:
        if daily.post_failure:
            free_cash.append(None)
            headroom.append(None)
            nav.append(None)
            continue
        value = daily.free_cash - math.fsum(amounts[name] for name in daily.obligations_overdue)
        if failure is not None and daily.day == failure.day:
            value = -failure.unmet_amount
        free_cash.append(daily.free_cash)
        headroom.append(value)
        nav.append(daily.nav)
    if min(v for v in headroom[1:] if v is not None) != outcome.outcome["min_headroom"]:
        raise SiteError(f"replay of {outcome.key}: the daily headroom misses the minimum")
    source = f"payload.claims[{outcome.index}] {REPLAY}"
    return {
        **_labelled(POLICIES, outcome.policy),
        "freeCash": _series(free_cash, "usd_m", SCENARIOS, source, note=REPLAYED),
        "headroom": _series(headroom, "usd_m", SCENARIOS, source, note=REPLAYED),
        "nav": _series(nav, "usd_m", SCENARIOS, source, note=REPLAYED),
        "outcome": _outcome_item(outcome),
    }


def _market_path(resolver: StudyResolver, outcome: _Outcome) -> Json:
    """Equity index change and 5-year zero rate of a catalogue cell's market path."""
    cell = Cell.from_key(outcome.key)
    states = resolver.scenario_path(cell, resolver.configuration(cell), resolver.parameters(cell))
    node = NODE_COMPONENTS.index(REFERENCE_NODE_COMPONENT)
    opening = states[0].equity_index
    source = f"payload.claims[{outcome.index}] {REPLAY}"
    return {
        "equityChange": _series(
            [state.equity_index / opening - 1.0 for state in states[: HORIZON + 1]],
            "share",
            SCENARIOS,
            source,
            note="Change in the equity total-return index since the opening close.",
        ),
        "fiveYearRate": _series(
            [state.node_rates[node] for state in states[: HORIZON + 1]],
            "rate",
            SCENARIOS,
            source,
            note="Five-year Treasury zero rate, continuously compounded.",
        ),
    }


def _replays(context: SiteContext, library: _Library, outcomes: Sequence[_Outcome]) -> list[Json]:
    """The replayed catalogue scenarios, each under every policy."""
    names = {d.name: key for key, defs in library.by_shock.items() for d in defs}
    groups: dict[tuple[str, str, float, str], dict[str, _Outcome]] = {}
    for o in outcomes:
        groups.setdefault((o.fund, o.point, o.standby, o.shock), {})[o.policy] = o
    resolver = StudyResolver.from_root(context.root)
    rows: list[Json] = []
    for fund, point, standby, name in REPLAYS:
        if name is not None:
            shock = names[name]
        else:
            shock = next(
                s
                for s in library.by_shock
                if len(
                    {bool(o.outcome["failed"]) for o in groups[(fund, point, standby, s)].values()}
                )
                > 1
            )
        group = groups[(fund, point, standby, shock)]
        rows.append(
            {
                "key": "|".join((fund, point, f"{standby:g}", shock)),
                "label": ", ".join(
                    (
                        library.label(shock)["label"],
                        FUNDS[fund],
                        FUNDING_POINTS[point],
                        STANDBY[standby],
                    )
                ),
                "fund": _labelled(FUNDS, fund),
                "funding": _labelled(FUNDING_POINTS, point),
                "standby": {"key": f"{standby:g}", "label": STANDBY[standby]},
                "scenario": library.label(shock),
                "market": _market_path(resolver, group[STOCHASTIC_POLICIES[0]]),
                "policies": [_replay(resolver, group[p]) for p in STOCHASTIC_POLICIES],
            }
        )
    return rows


def _standby_choices() -> list[dict[str, str]]:
    return [{"key": f"{k:g}", "label": v} for k, v in STANDBY.items()]


def build_stress_scenarios(context: SiteContext) -> Mapping[str, object]:
    """Dataset ``stress-scenarios``."""
    library = _library(context)
    outcomes = _catalogue_outcomes(context, library)
    groups: dict[tuple[str, str, float, str], list[_Outcome]] = {}
    for o in outcomes:
        groups.setdefault((o.fund, o.point, o.standby, o.policy), []).append(o)
    counts: list[Json] = []
    for fund in FUNDS:
        for point in FUNDING_POINTS:
            for standby in STANDBY:
                if (fund, point, standby, STOCHASTIC_POLICIES[0]) not in groups:
                    continue
                by_policy: list[Json] = []
                for policy in STOCHASTIC_POLICIES:
                    group = groups[(fund, point, standby, policy)]
                    failed = sum(1 for o in group if o.outcome["failed"])
                    by_policy.append(
                        figure(
                            failed,
                            "count",
                            SCENARIOS,
                            "payload.claims[*].value.outcome.failed, counted where "
                            "value.context is this fund, funding point, standby limit and policy",
                            events=failed,
                            trials=len(group),
                        )
                    )
                counts.append(
                    {
                        "key": "|".join((fund, point, f"{standby:g}")),
                        "label": f"{FUNDS[fund]}, {FUNDING_POINTS[point]}, {STANDBY[standby]}",
                        "fund": _labelled(FUNDS, fund),
                        "funding": _labelled(FUNDING_POINTS, point),
                        "standby": {"key": f"{standby:g}", "label": STANDBY[standby]},
                        "byPolicy": by_policy,
                    }
                )
    return {
        "notes": {
            "catalogue": (
                "Deterministic market scenarios: each move is applied from day 5 and then held. "
                "Each outcome is exact for the stated scenario; no probability is attached."
            ),
            "severity": (
                "Severity measures how unusual the total move is against the size and "
                "co-movement of daily moves over the full sample; larger is more extreme."
            ),
            "optimising": OPTIMISING_DISCLOSURE,
            "headroom": HEADROOM_NOTE,
        },
        "funds": _choices(FUNDS),
        "funding": _choices(FUNDING_POINTS),
        "standby": _standby_choices(),
        "policies": _choices(POLICIES),
        "scenarios": _catalogue_scenarios(library),
        "failingCounts": counts,
        "replays": _replays(context, library, outcomes),
    }


def build_stress_catalogue(context: SiteContext) -> Mapping[str, object]:
    """Dataset ``stress-catalogue``."""
    library = _library(context)
    groups: dict[tuple[str, str], dict[str, _Outcome]] = {}
    for o in _catalogue_outcomes(context, library):
        if o.fund == CATALOGUE_FUND and o.standby == CATALOGUE_STANDBY:
            groups.setdefault((o.point, o.shock), {})[o.policy] = o
    rows = [
        {
            "key": "|".join((point, shock)),
            "label": f"{library.label(shock)['label']}, {FUNDING_POINTS[point]}",
            "funding": _labelled(FUNDING_POINTS, point),
            "scenario": library.label(shock),
            "outcomes": [_outcome_item(group[p]) for p in STOCHASTIC_POLICIES],
        }
        for point in FUNDING_POINTS
        for shock in library.by_shock
        if (group := groups.get((point, shock))) is not None
    ]
    return {
        "fund": _labelled(FUNDS, CATALOGUE_FUND),
        "standby": {"key": f"{CATALOGUE_STANDBY:g}", "label": STANDBY[CATALOGUE_STANDBY]},
        "policies": _choices(POLICIES),
        "rows": rows,
    }


# Counterparty -----------------------------------------------------------------------------


def _dealers(context: SiteContext) -> list[Json]:
    """The two dealer relationships of the reference configuration."""
    config = _record(context, REFERENCE_CONFIG)
    file = REFERENCE_CONFIG
    rows: list[Json] = []
    for a, agreement in enumerate(config["agreements"]):
        dealer = agreement["dealer_id"]
        vm, ia = agreement["variation_margin"], agreement["independent_amount"]
        vm_path, ia_path = (
            f"agreements[{a}].variation_margin",
            f"agreements[{a}].independent_amount",
        )
        trades: list[Json] = []
        required: list[float] = []
        for t, trade in enumerate(config["trades"]):
            if trade["netting_set"] != dealer:
                continue
            if trade["instrument"] == "equity_forward":
                rate, rate_path = float(ia["equity_forward_rate"]), f"{ia_path}.equity_forward_rate"
            else:
                bucket = trade["duration_bucket"]
                rate, rate_path = float(ia["swap_rates"][bucket]), f"{ia_path}.swap_rates.{bucket}"
            required.append(rate * float(trade["notional"]))
            trades.append(
                {
                    "instrument": _labelled(INSTRUMENTS, trade["instrument"]),
                    "position": _labelled(POSITIONS, trade["position"]),
                    "notional": figure(
                        float(trade["notional"]), "usd_m", file, f"trades[{t}].notional"
                    ),
                    "independentAmountRate": figure(rate, "share", file, rate_path),
                }
            )
        posted = [
            (i, line)
            for i, line in enumerate(config["inventory"])
            if line["location"] == "custodian" and line["dealer_id"] == dealer
        ]
        rows.append(
            {
                **_labelled(DEALERS, dealer),
                "trades": trades,
                "variationMargin": {
                    "collateral": "USD cash",
                    "threshold": figure(
                        float(vm["threshold"]), "usd_m", file, f"{vm_path}.threshold"
                    ),
                    "minimumTransfer": figure(
                        float(vm["minimum_transfer_amount"]),
                        "usd_m",
                        file,
                        f"{vm_path}.minimum_transfer_amount",
                    ),
                    "callLagDays": figure(
                        int(vm["call_lag_days"]), "days", file, f"{vm_path}.call_lag_days"
                    ),
                    "callTime": vm["call_time"][:5],
                    "settlementTime": vm["settlement_time"][:5],
                    "receivedCashUsable": vm["received_cash_use"] == "usable",
                },
                "independentAmount": {
                    "required": figure(
                        math.fsum(required),
                        "usd_m",
                        file,
                        f"{ia_path} rates times the notional of each trade of the netting set",
                    ),
                    "segregated": ia["custody"] == "segregated_custodian",
                    "callThreshold": figure(
                        float(ia["call_threshold"]), "usd_m", file, f"{ia_path}.call_threshold"
                    ),
                    "postedSecurities": [
                        {
                            **_labelled(LINES, line["line_id"]),
                            "marketValue": figure(
                                float(line["market_value"]),
                                "usd_m",
                                file,
                                f"inventory[{i}].market_value",
                            ),
                        }
                        for i, line in posted
                    ],
                },
            }
        )
    return rows


def _exposure_profiles(context: SiteContext) -> dict[str, object]:
    """Exposure profiles of each dealer and both together, with their statistics."""
    payload = _record(context, EXPOSURE)["payload"]
    exposure = payload["exposure"]
    profiles: list[Json] = []
    for p, profile in enumerate(exposure["profiles"]):
        if profile["move"] != 0.0:
            continue
        path = f"payload.exposure.profiles[{p}]"
        pfe: dict[str, Json] = {}
        for q, level in enumerate(profile["potential_future_exposure"]):
            pfe[f"q{round(float(level['level']) * 100):d}"] = {
                **_series(
                    level["value"],
                    "usd_m",
                    EXPOSURE,
                    f"{path}.potential_future_exposure[{q}].value",
                    lower=level["lower"],
                    upper=level["upper"],
                ),
                "daysTargetNotMet": figure(
                    int(level["days_target_not_met"]),
                    "count",
                    EXPOSURE,
                    f"{path}.potential_future_exposure[{q}].days_target_not_met",
                ),
            }
        period = profile["margin_period"]
        profiles.append(
            {
                "key": "|".join(
                    (
                        profile["netting_set"],
                        profile["measure"],
                        "-" if period is None else str(period),
                    )
                ),
                "label": ", ".join(
                    (NETTING_SETS[profile["netting_set"]], MEASURES[profile["measure"]])
                    + (() if period is None else (f"{period}-day close-out period",))
                ),
                "dealer": _labelled(NETTING_SETS, profile["netting_set"]),
                "measure": _labelled(MEASURES, profile["measure"]),
                "closeOutDays": None
                if period is None
                else figure(int(period), "days", EXPOSURE, f"{path}.margin_period"),
                "trials": figure(int(profile["n_paths"]), "count", EXPOSURE, f"{path}.n_paths"),
                "expectedPositive": figure(
                    _number(profile["epe"]), "usd_m", EXPOSURE, f"{path}.epe"
                ),
                "effectiveExpectedPositive": figure(
                    _number(profile["effective_epe"]), "usd_m", EXPOSURE, f"{path}.effective_epe"
                ),
                "expected": _series(profile["expected"], "usd_m", EXPOSURE, f"{path}.expected"),
                "expectedStandardError": _series(
                    profile["expected_standard_error"],
                    "usd_m",
                    EXPOSURE,
                    f"{path}.expected_standard_error",
                ),
                "positiveShare": _series(
                    profile["positive_share"], "share", EXPOSURE, f"{path}.positive_share"
                ),
                "pfe": pfe,
            }
        )
    return {
        "notes": {
            "exposure": (
                "Exposure is what the fund would lose if a dealer defaulted: trade value owed "
                "to the fund, less margin received, plus margin posted and unpaid interest. "
                "Independent amount at a segregated custodian stays the fund's property."
            ),
            "split": (
                "At close-out, exposure splits into posted collateral at risk and replacement "
                "cost; the two add up to exposure at close-out after collateral."
            ),
            "engine": "Both parties perform and nothing defaults while exposure is measured.",
        },
        "dealers": _choices(NETTING_SETS),
        "measures": _choices(MEASURES),
        "trials": figure(int(exposure["n_paths"]), "count", EXPOSURE, "payload.exposure.n_paths"),
        "horizonDays": figure(
            int(exposure["horizon"]), "days", EXPOSURE, "payload.exposure.horizon"
        ),
        "market": _labelled(MARKETS, payload["regime"]),
        "law": _labelled(LAWS, payload["law"]),
        "profiles": profiles,
    }


def _default_model(context: SiteContext) -> Json:
    """Default-intensity settings and their default probability over the horizon."""
    scales = _record(context, INTENSITY)
    manifest = _record(context, INTENSITY_MANIFEST)
    presets: list[Json] = []
    for m, preset in enumerate(manifest["presets"]):
        name = preset["name"]
        c = next(
            i
            for i, case in enumerate(scales["cases"])
            if case["preset"] == name and case["beta"] == 0.0
        )
        target = scales["cases"][c]["target"]
        presets.append(
            {
                **_labelled(PRESETS, name),
                "comparison": PRESET_COMPARISONS[name],
                "annualIntensity": figure(
                    float(preset["annual_intensity"]),
                    "rate",
                    INTENSITY_MANIFEST,
                    f"presets[{m}].annual_intensity",
                ),
                "horizonDefaultProbability": figure(
                    _number(target[HORIZON]), "share", INTENSITY, f"cases[{c}].target[{HORIZON}]"
                ),
                "cumulativeDefaultProbability": _series(
                    target, "share", INTENSITY, f"cases[{c}].target"
                ),
            }
        )
    dependence = _record(context, DEPENDENCE)
    return {
        "description": (
            "Each dealer defaults at a daily intensity set to match a target default curve over "
            "the 30 days; the dependence setting links that intensity to a running equity "
            "sell-off. Default settings are synthetic, not calibrated to any dealer."
        ),
        "dependence": (
            "A dependence setting above zero makes default more likely after equity falls; "
            "below zero, after equity rises; at zero, default does not depend on the market."
        ),
        "closeOut": (
            "At a default, margin stops; the close-out value is fixed ten business days later. "
            "The fund pays an amount owed in full the next day; an amount owed to the fund is "
            "an unsecured claim with 40% recovery and no recovery cash within the horizon."
        ),
        "recoveryRate": figure(
            float(dependence["settings"]["recovery_rate"]),
            "share",
            DEPENDENCE,
            "settings.recovery_rate",
        ),
        "presets": presets,
    }


def _student_cases(record: Json) -> Iterator[tuple[str, str, Json]]:
    """Book, field path and case of every case with fat-tailed moves, in record order."""
    for b, book in enumerate(record["books"]):
        for law_index, law in enumerate(book["laws"]):
            if law["law"] != "student_t":
                continue
            for c, case in enumerate(law["cases"]):
                yield book["book"], f"books[{b}].laws[{law_index}].cases[{c}]", case


def _defaults_sampled(context: SiteContext) -> list[Json]:
    """Defaults sampled within the horizon on the trials of the dependence measure."""
    record = _record(context, DEPENDENCE)
    rows: list[Json] = []
    for book, root, case in _student_cases(record):
        if book != "reference":
            continue
        by_dealer: list[Json] = []
        for dealer in DEALERS:
            d, item = next(
                (d, item)
                for d, item in enumerate(case["dependence"])
                if item["dealer"] == dealer
                and item["move"] == 0.0
                and item["margin_period"] == 1
                and item["basis"] == "collateralised"
            )
            path = f"{root}.dependence[{d}]"
            low, high = item["sampled_default_interval"]
            events, trials = int(item["sampled_defaults"]), int(item["n_paths"])
            by_dealer.append(
                figure(
                    events / trials,
                    "share",
                    DEPENDENCE,
                    f"{path}.sampled_defaults over {path}.n_paths",
                    lower=_number(low),
                    upper=_number(high),
                    events=events,
                    trials=trials,
                )
            )
        rows.append(
            {
                "key": "|".join((case["preset"], f"{case['beta']:g}")),
                "label": f"{PRESETS[case['preset']]}, {_setting(float(case['beta']))['label']}",
                "preset": _labelled(PRESETS, case["preset"]),
                "setting": _setting(float(case["beta"])),
                "byDealer": by_dealer,
            }
        )
    return rows


def _credit_losses(context: SiteContext) -> list[Json]:
    """Expected credit loss of each dealer on the fund's book with fat-tailed moves, by
    default-intensity and dependence setting, after and before collateral."""
    register = _claims(context, CREDIT_LOSS)
    index: dict[tuple[str, str, str, str], tuple[int, Json]] = {}
    settings: dict[tuple[str, str], None] = {}
    for i, claim in enumerate(register.claims):
        parts = _parts(claim["subject"])
        if claim["status"] != "reported" or parts["book"] != "reference":
            continue
        if parts["law"] != "student_t":
            continue
        index[(parts["preset"], parts["beta"], parts["dealer"], parts["basis"])] = (i, claim)
        settings[(parts["preset"], parts["beta"])] = None
    rows: list[Json] = []
    for preset, beta in settings:
        by_dealer: list[Json] = []
        for dealer in DEALERS:
            entry: dict[str, Any] = {}
            for basis, name in (("collateralised", "after"), ("uncollateralised", "before")):
                i, claim = index[(preset, beta, dealer, basis)]
                value = claim["value"]
                spread = value["calibration_spread"]
                path = f"payload.claims[{i}].value"
                entry[name] = figure(
                    _number(value["expected_loss"]),
                    "usd_m",
                    CREDIT_LOSS,
                    f"{path}.expected_loss",
                    lower=_number(spread["minimum"]),
                    upper=_number(spread["maximum"]),
                    trials=int(value["n_paths"]),
                    note="Lower and upper: range across ten calibration sets.",
                )
            by_dealer.append(entry)
        rows.append(
            {
                "key": "|".join((preset, beta)),
                "label": f"{PRESETS[preset]}, {_setting(float(beta))['label']}",
                "preset": _labelled(PRESETS, preset),
                "setting": _setting(float(beta)),
                "byDealer": by_dealer,
            }
        )
    return rows


def _dependence(context: SiteContext) -> Json:
    """Dependence measure on both books by setting, netting set, basis and close-out period,
    at the medium default intensity, fat-tailed moves and no further move at default."""
    record = _record(context, DEPENDENCE)
    periods = [int(p) for p in record["settings"]["margin_periods"]]
    rows: list[Json] = []
    for book, root, case in _student_cases(record):
        if case["preset"] != DEPENDENCE_PRESET:
            continue
        found = {
            (item["dealer"], item["basis"], int(item["margin_period"])): (d, item)
            for d, item in enumerate(case["dependence"])
            if item["move"] == 0.0
        }
        for dealer in NETTING_SETS:
            for basis in BASES:
                by_period: list[Json] = []
                for period in periods:
                    d, item = found[(dealer, basis, period)]
                    low, high = item["interval"]
                    by_period.append(
                        figure(
                            _number(item["value"]),
                            "ratio",
                            DEPENDENCE,
                            f"{root}.dependence[{d}].value",
                            lower=_number(low),
                            upper=_number(high),
                            events=int(item["sampled_defaults"]),
                            trials=int(item["n_paths"]),
                        )
                    )
                rows.append(
                    {
                        "key": "|".join((book, f"{case['beta']:g}", dealer, basis)),
                        "label": ", ".join(
                            (
                                BOOKS[book],
                                _setting(float(case["beta"]))["label"],
                                NETTING_SETS[dealer],
                                BASES[basis],
                            )
                        ),
                        "book": _labelled(BOOKS, book),
                        "setting": _setting(float(case["beta"])),
                        "dealer": _labelled(NETTING_SETS, dealer),
                        "basis": _labelled(BASES, basis),
                        "byCloseOut": by_period,
                    }
                )
    return {
        "preset": _labelled(PRESETS, DEPENDENCE_PRESET),
        "law": _labelled(LAWS, "student_t"),
        "closeOutPeriods": [{"key": str(p), "label": f"{p}-day close-out period"} for p in periods],
        "books": _choices(BOOKS),
        "rows": rows,
    }


def _close_out(path: str, value: Json, unit: str) -> dict[str, object]:
    """A close-out figure with the trials it is taken over, those on which it is not defined
    and those with a computational status."""
    item = figure(
        _number(value["estimate"]),
        unit,
        HEADLINE,
        path,
        lower=_number(value["lower"]),
        upper=_number(value["upper"]),
        events=int(value["events"]) if unit == "share" else None,
        trials=int(value["n_paths"]),
    )
    item["trialCount"] = figure(int(value["n_paths"]), "count", HEADLINE, f"{path}.n_paths")
    item["notDefined"] = figure(int(value["not_defined"]), "count", HEADLINE, f"{path}.not_defined")
    item["computational"] = figure(
        int(value["computational"]), "count", HEADLINE, f"{path}.computational"
    )
    return item


def _arm(path: str, value: Json, arm: str) -> dict[str, object]:
    """The weighted failure incidence of one arm of a default contrast, with its failing
    trials; with no failure, ``no_failure_observed`` with the one-sided zero-event bound."""
    rate = float(value[f"{arm}_rate"])
    events = int(value[f"{arm}_only"]) + int(value["both"])
    n = int(value["n_pairs"])
    if events == 0:
        return figure(
            0.0,
            "share",
            DEFAULT_EFFECT,
            f"{path}.{arm}_rate",
            status="no_failure_observed",
            lower=0.0,
            upper=_number(value["resolution_bound"]),
            events=0,
            trials=n,
            note=NONE_OBSERVED,
        )
    return figure(
        _number(rate),
        "share",
        DEFAULT_EFFECT,
        f"{path}.{arm}_rate",
        events=events,
        trials=n,
        note=WEIGHTED_ARM,
    )


def _default_effects(context: SiteContext) -> list[Json]:
    """Liquidity effect on the reference fund of a forced default of Dealer A."""
    rows: list[Json] = []
    register = _claims(context, DEFAULT_EFFECT)
    for i, entry in enumerate(_headline(context, "interaction")["default_effects"]):
        if entry["status"] != "reported":
            continue
        path = f"payload.interaction.default_effects[{i}]"
        failure, headroom = entry["failure"], entry["min_headroom"]
        n = int(failure["n_pairs"])
        claim_path, claim = register.find(entry["contrast"])
        j = next(
            j for j, item in enumerate(claim["value"]["binary"]) if item["outcome"] == "failure"
        )
        arm_path, arm = f"{claim_path}.binary[{j}]", claim["value"]["binary"][j]
        if (arm["base_rate"], arm["other_rate"]) != (failure["base_rate"], failure["other_rate"]):
            raise SiteError(f"{entry['contrast']}: the register and the headline differ")
        rows.append(
            {
                "key": "|".join(
                    (
                        entry["covariance"],
                        entry["funding"],
                        entry["base_policy"],
                        f"{entry['beta']:g}",
                    )
                ),
                "label": ", ".join(
                    (
                        MARKETS[entry["covariance"]],
                        FUNDING[entry["funding"]],
                        POLICIES[entry["base_policy"]],
                        _setting(float(entry["beta"]))["label"],
                    )
                ),
                "fund": _labelled(FUNDS, REFERENCE),
                "market": _labelled(MARKETS, entry["covariance"]),
                "funding": _labelled(FUNDING, entry["funding"]),
                "policy": _labelled(POLICIES, entry["base_policy"]),
                "dealer": _labelled(DEALERS, entry["dealer"]),
                "setting": _setting(float(entry["beta"])),
                "trials": figure(n, "count", HEADLINE, f"{path}.failure.n_pairs"),
                "failureWithout": _arm(arm_path, arm, "base"),
                "failureWith": _arm(arm_path, arm, "other"),
                "failureChange": figure(
                    _number(failure["difference"]),
                    "pp",
                    HEADLINE,
                    f"{path}.failure.difference",
                    lower=_number(failure["lower"]),
                    upper=_number(failure["upper"]),
                    trials=n,
                ),
                "headroomWithout": figure(
                    _number(headroom["base_value"]),
                    "usd_m",
                    HEADLINE,
                    f"{path}.min_headroom.base_value",
                ),
                "headroomWith": figure(
                    _number(headroom["other_value"]),
                    "usd_m",
                    HEADLINE,
                    f"{path}.min_headroom.other_value",
                ),
                "headroomChange": figure(
                    _number(headroom["difference"]),
                    "usd_m",
                    HEADLINE,
                    f"{path}.min_headroom.difference",
                    lower=_number(headroom["lower"]),
                    upper=_number(headroom["upper"]),
                    trials=int(headroom["n_pairs"]),
                ),
                "closeOutInHorizon": _close_out(
                    f"{path}.close_out_in_horizon_share",
                    entry["close_out_in_horizon_share"],
                    "share",
                ),
                "trappedCollateral": _close_out(
                    f"{path}.trapped_collateral", entry["trapped_collateral"], "usd_m"
                ),
                "cashPayable": _close_out(
                    f"{path}.cash_payable_at_close_out", entry["cash_payable_at_close_out"], "usd_m"
                ),
                "adjustedP": _adjusted(HEADLINE, f"{path}.p_value_holm", entry["p_value_holm"]),
            }
        )
    return rows


def build_counterparty(context: SiteContext) -> Mapping[str, object]:
    """Dataset ``counterparty``."""
    return {
        "notes": {
            "creditLoss": (
                "Expected credit loss over the 30 days at 40% recovery, undiscounted, under "
                "modelled default probabilities; not a valuation adjustment."
            ),
            "dependence": (
                "The dependence measure compares exposure on default days with average "
                "exposure: 1 means no wrong-way effect; above 1, exposure tends to be higher "
                "when a dealer defaults."
            ),
            "weak": (
                "With daily cash margin, exposure at default is mostly the market move during "
                "the close-out period, so dependence on margined exposure is weak by "
                "construction."
            ),
            "closeOut": (
                "Close-out figures state apart the trials each figure covers, those on which "
                "the figure is not defined (the fund failed first, or close-out fell after day "
                "30) and those excluded after a calculation error."
            ),
            "forcedDefault": (
                "Dealer A is forced to default, with the default day weighted by the medium "
                "default intensity; Dealer B continues to perform."
            ),
            "solvency": LIQUIDITY_NOT_SOLVENCY,
        },
        "dealers": _dealers(context),
        "defaultModel": _default_model(context),
        "defaultsSampled": _defaults_sampled(context),
        "creditLosses": _credit_losses(context),
        "dependence": _dependence(context),
        "defaultEffects": _default_effects(context),
    }


def build_counterparty_exposure(context: SiteContext) -> Mapping[str, object]:
    """Dataset ``counterparty-exposure``."""
    return _exposure_profiles(context)


DATASETS: Final[Mapping[str, Dataset]] = {
    "stress": build_stress,
    "stress-outcomes": build_stress_outcomes,
    "stress-differences": build_stress_differences,
    "stress-scenarios": build_stress_scenarios,
    "stress-catalogue": build_stress_catalogue,
    "counterparty": build_counterparty,
    "counterparty-exposure": build_counterparty_exposure,
}
"""Datasets of this module, by name."""

__all__ = [
    "DATASETS",
    "build_counterparty",
    "build_counterparty_exposure",
    "build_stress",
    "build_stress_catalogue",
    "build_stress_differences",
    "build_stress_outcomes",
    "build_stress_scenarios",
]
