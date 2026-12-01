"""Datasets of the reverse-stress view, the methodology view and the shared label map.

``reverse`` holds the least-severe failing shocks found by the published reverse-stress
searches: the two lattice-wide frontiers of the reference fund (waterfall and buffer, five-day
ramp, 192 funding points each), the named funding points of every searched configuration and
policy, the search's domain and resolution, the audit of its assumption and the searches
repeated with the full scan, all read from the stored search records under
``data/study/reverse``, the pooled audit and the headline record. A few reported failing
shocks are replayed through the event engine to read their day-by-day ledger; each replay is
checked against its published failure record (status, day, obligation, counterparty,
amount, unmet amount and NAV at failure, exactly) and is not exported when it differs.

``methodology`` holds the plain-language text blocks of the methodology view, reworded from
the technical report, with every number a figure read from a record or a committed
configuration. ``meta`` holds the label of every internal key the datasets use, the units and
formatting rules, the standing statements and the scale of the published work.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final
from urllib.parse import parse_qs, urlsplit

from marginbound.reporting.disclosure import search_unconverged
from marginbound.reporting.site import Dataset, SiteContext, SiteError, figure

REPOSITORY: Final = "https://github.com/VM25/funding-lab"
"""Public repository of the study."""
HEADLINE: Final = "data/study/headline/headline.json"
AUDIT: Final = "data/study/reverse_audit/pooled.json"
PLAN: Final = "data/study/study_plan/plan.json"
LATTICE: Final = "config/lattice.json"
REFERENCE: Final = "config/reference.json"
PARAMETERS: Final = "data/calibration/parameters.json"
MANIFEST: Final = "data/manifest.json"
SESSIONS: Final = "data/study/run_sessions/summary.json"
PUBLICATION: Final = "data/study/publication/manifest.json"
SAMPLE: Final = "data/study/reproduction_sample/sample.json"
SOLVENCY: Final = "data/study/claim_register/solvency_at_failure.json"
REVERSE_DIR: Final = "data/study/reverse"
REPEAT_SUFFIX: Final = "-full-scan"
"""Suffix of the record of a search repeated with the full scan."""
LSS: Final = "payload.least_severe_shock"
"""Field of the reverse-stress section of the headline record."""

FRONTIER_CONFIGURATION: Final = "lev14-cash10"
FRONTIER_RAMP: Final = 5
FRONTIER_POLICIES: Final = ("waterfall", "buffer")
FRONTIER_PARTS: Final = ("frontier", "named")
NAMED_PARTS: Final = ("named", "one_day", "optimised")
STUDY_CONFIGURATIONS: Final = (
    "lev14-cash10",
    "lev24-cash10",
    "lev44-cash10",
    "lev64-cash10",
    "lev14-cash5",
    "lev14-cash20",
)
"""Configurations of the published results, reference first."""
POLICIES: Final = ("no_sales", "waterfall", "buffer", "borrowed_buffer", "rolling_horizon")
RAMPS: Final = (5, 1)
NODE_3M: Final = 0
NODE_5Y: Final = 5
NODE_10Y: Final = 7
"""Indexes of the 3-month, 5-year and 10-year zero-rate nodes."""
MOVE_TOLERANCE: Final = 1e-12
"""Largest difference allowed between the published 3-month move and the one rebuilt from
the calibrated loadings."""

# Labels ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Label:
    """Short and long label of an internal key."""

    short: str
    long: str


FUNDS: Final[dict[str, Label]] = {
    "lev14-cash10": Label(
        "Reference fund (leverage 1.4x, cash buffer 10)",
        "Reference fund: leverage 1.4x, opening free cash of USD 10m, NAV USD 100m",
    ),
    "lev24-cash10": Label(
        "Leverage 2.4x", "Leverage 2.4x, opening free cash of USD 10m, NAV USD 100m"
    ),
    "lev44-cash10": Label(
        "Leverage 4.4x", "Leverage 4.4x, opening free cash of USD 10m, NAV USD 100m"
    ),
    "lev64-cash10": Label(
        "Leverage 6.4x", "Leverage 6.4x, opening free cash of USD 10m, NAV USD 100m"
    ),
    "lev14-cash5": Label(
        "Cash buffer 5", "Leverage 1.4x, opening free cash of USD 5m, NAV USD 100m"
    ),
    "lev14-cash20": Label(
        "Cash buffer 20", "Leverage 1.4x, opening free cash of USD 20m, NAV USD 100m"
    ),
    "lev24-cash5": Label(
        "Leverage 2.4x, cash buffer 5",
        "Leverage 2.4x, opening free cash of USD 5m, NAV USD 100m",
    ),
    "lev24-cash20": Label(
        "Leverage 2.4x, cash buffer 20",
        "Leverage 2.4x, opening free cash of USD 20m, NAV USD 100m",
    ),
    "lev44-cash5": Label(
        "Leverage 4.4x, cash buffer 5",
        "Leverage 4.4x, opening free cash of USD 5m, NAV USD 100m",
    ),
    "lev44-cash20": Label(
        "Leverage 4.4x, cash buffer 20",
        "Leverage 4.4x, opening free cash of USD 20m, NAV USD 100m",
    ),
    "lev64-cash5": Label(
        "Leverage 6.4x, cash buffer 5",
        "Leverage 6.4x, opening free cash of USD 5m, NAV USD 100m",
    ),
}
"""Every configuration of the committed grid; the six of the published results first."""
FUNDING: Final[dict[str, Label]] = {
    "normal": Label("Normal funding", "Normal funding: lender rolls and lends as usual"),
    "tightened": Label(
        "Tightened funding",
        "Tightened funding: half of overnight repo rolled on day 5, haircut 7%, "
        "no uncommitted borrowing",
    ),
    "severe": Label(
        "Severe funding",
        "Severe funding: a quarter of overnight repo rolled on day 5, haircut 10%, "
        "no uncommitted borrowing, term repo not renewed, independent amount raised by half",
    ),
    "complete_withdrawal": Label(
        "Complete withdrawal",
        "Complete withdrawal of overnight repo on day 5, haircut 5%, no uncommitted borrowing",
    ),
}
MARKETS: Final[dict[str, Label]] = {
    "full": Label("Full-sample market", "Market moves sized on daily data from 2018 to 2025"),
    "rate_stressed": Label(
        "Rate-stressed market", "Market moves sized on the rate-stressed window, 2022 to 2023"
    ),
    "equity_stressed": Label(
        "Equity-stressed market",
        "Market moves sized on the equity-stressed window, 2020 to 2021",
    ),
    "calm": Label("Calm market", "Market moves sized on the calm window, 2019 to 2020"),
}
LAWS: Final[dict[str, Label]] = {
    "student_t": Label(
        "Fat-tailed moves", "Daily market moves with fatter tails than the normal distribution"
    ),
    "gaussian": Label(
        "Normal-distribution moves", "Daily market moves drawn from the normal distribution"
    ),
}
POLICY_LABELS: Final[dict[str, Label]] = {
    "no_sales": Label(
        "Never sells",
        "Meets collateral calls with free securities where possible and funds cash needs "
        "from free cash, then uncommitted borrowing, then the standby facility, without "
        "selling assets.",
    ),
    "waterfall": Label(
        "Waterfall",
        "Looks one day ahead and covers a projected shortfall by selling free Treasuries "
        "shortest first, then withdrawing pledged Treasuries, then selling equities within "
        "the daily limit.",
    ),
    "buffer": Label(
        "Buffer",
        "Follows the waterfall and also restores free cash to the opening level by "
        "selling, borrowing only what sales cannot cover in time.",
    ),
    "borrowed_buffer": Label(
        "Borrowed buffer",
        "Restores free cash to the opening level like the buffer policy, but borrows first "
        "and sells only what borrowing cannot cover.",
    ),
    "rolling_horizon": Label(
        "Optimising",
        "Each morning plans the next five business days to keep every payment met, then to "
        "keep a liquidity reserve, then to limit cost, and carries out only the plan for "
        "the first day.",
    ),
}
"""Policies, with a one-sentence description as the long label."""
COUNTERPARTIES: Final[dict[str, Label]] = {
    "dealer_a": Label("Dealer A", "Dealer A: short equity forward and pay-fixed swap"),
    "dealer_b": Label("Dealer B", "Dealer B: short equity forward and pay-fixed swap"),
    "repo_lender": Label("Repo lender", "Repo lender: repo, incremental and standby funding"),
}
OBLIGATIONS: Final[dict[str, Label]] = {
    "overnight_repo": Label(
        "Overnight repo repayment", "Overnight repo not rolled by the lender, with interest"
    ),
    "incremental_borrowing": Label(
        "Incremental borrowing repayment", "Uncommitted borrowing not rolled, with interest"
    ),
    "term_repo": Label("Term repo repayment", "Term repo principal and interest at maturity"),
    "standby_interest": Label("Standby interest", "Interest on standby facility draws"),
    "standby_principal": Label("Standby repayment", "Repayment of standby facility draws"),
    "repo_pool_top_up": Label(
        "Repo collateral top-up", "Treasuries delivered to the repo pool against a shortfall"
    ),
    "standby_pool_top_up": Label(
        "Standby collateral top-up",
        "Treasuries delivered to the standby pool against a shortfall",
    ),
    "independent_amount_delivery": Label(
        "Independent amount delivery", "Treasuries delivered as independent amount to a dealer"
    ),
    "repo_deficit_cash": Label(
        "Repo collateral shortfall in cash", "Cash part of a repo collateral shortfall"
    ),
    "standby_deficit_cash": Label(
        "Standby collateral shortfall in cash", "Cash part of a standby collateral shortfall"
    ),
    "independent_amount_deficit_cash": Label(
        "Independent amount shortfall in cash", "Cash part of an independent amount shortfall"
    ),
    "variation_margin": Label(
        "Variation margin", "Cash variation margin owed to a dealer on a margin call"
    ),
    "close_out": Label("Close-out payment", "Close-out amount owed to a defaulted dealer"),
    "collateral_interest": Label("Interest on collateral", "Interest owed on collateral held"),
    "commitment_fee": Label("Commitment fee", "Fee on the committed standby facility"),
}
TERMS: Final[dict[str, Label]] = {
    "reference": Label("Reference terms", "Contract terms of the reference fund"),
    "renewal_notice_days:0": Label(
        "Renewal notice 0 days", "Term repo renewal notified on the day, not two days ahead"
    ),
    "renewal_notice_days:1": Label(
        "Renewal notice 1 day", "Term repo renewal notified one day ahead, not two"
    ),
    "received_margin_use:restricted": Label(
        "Received margin restricted",
        "Cash margin received from a dealer cannot meet other payments",
    ),
    "same_cutoff_netting:on": Label(
        "Same-deadline netting", "Margin payments due at the same deadline are netted"
    ),
    "independent_amount_custody:held_by_dealer": Label(
        "Independent amount held by dealer",
        "Independent amount held by the dealer, not at a segregated custodian",
    ),
    "grace_period_days:1": Label(
        "One-day grace period", "A missed dealer payment can be cured the next business day"
    ),
    "pledged_unwind:not_allowed": Label(
        "No withdrawals from repo pool",
        "Pledged Treasuries cannot be withdrawn from the repo pool for sale",
    ),
    "repo_tenor:all_overnight": Label(
        "All repo overnight", "All repo funding rolled overnight, with no term tranches"
    ),
    "repo_tenor:all_term": Label("All repo term", "All repo funding in committed term tranches"),
    "nav_decline_termination:on": Label(
        "Termination on NAV decline",
        "Dealers may terminate when NAV falls below a set share of opening NAV",
    ),
    "standby_limit:0": Label("No standby facility", "Committed standby facility removed"),
    "standby_limit:10": Label("Standby facility 10", "Standby facility raised to USD 10m"),
}
"""Contract-term variants, keyed ``term:level``; the standby limits as ``standby_limit``."""
STATUSES: Final[dict[str, Label]] = {
    "computed": Label("Reported", "Reported from the published results"),
    "not_computed": Label("Not computed", "Not computed; no figure is estimated or filled"),
    "no_failure_observed": Label(
        "No failure observed", "No failure observed in the trials, shown with an upper bound"
    ),
    "not_applicable": Label("Not applicable", "The quantity does not apply to this case"),
    "unconverged": Label(
        "Not settled", "The search did not settle, so no least severe shock is stated"
    ),
    "valid": Label("Every obligation met", "Every payment and delivery met over 30 days"),
    "liquidity_failure": Label(
        "Liquidity failure", "A contractual payment or delivery missed at the deadline"
    ),
    "invalid_input": Label("Excluded", "Excluded from results: inputs not usable"),
    "optimiser_error": Label("Excluded", "Excluded from results: plan not completed"),
    "computational_error": Label("Excluded", "Excluded from results: calculation incomplete"),
}
OUTCOMES: Final[dict[str, Label]] = {
    "failure_found": Label(
        "Failure found",
        "Least severe failing shock found by the search at the search resolution",
    ),
    "flat_path_failure": Label(
        "Fails with no market shock",
        "The fund fails on an unmoving market at these funding terms",
    ),
    "numerical_only": Label(
        "Negligible failure only",
        "Least severe failure found is a negligible failure, below one US dollar; no "
        "economically significant failure is stated",
    ),
    "unconverged": Label(
        "Search not settled",
        "A failure was found but the final check found a closer one; no least severe "
        "shock is stated",
    ),
    "no_failure_found": Label(
        "No failure found within the searched range",
        "No failing shock found up to the largest severity searched; not a statement that "
        "the fund cannot fail",
    ),
    "not_computed": Label("Not computed", "This combination was not searched"),
}
"""Outcome of a reverse-stress search at one funding point."""
METHODS: Final[dict[str, Label]] = {
    "probe_bisect": Label(
        "Directional search", "Each direction tried at the best severity so far, then narrowed"
    ),
    "full_scan": Label(
        "Full scan", "Every direction tried at every severity step until the first failure"
    ),
}
RAMP_LABELS: Final[dict[str, Label]] = {
    "5": Label("Over five days", "Shock phased in over five business days from day 5"),
    "1": Label("In one day", "Whole shock applied on day 5"),
}
STANDBY_LABELS: Final[dict[str, Label]] = {
    "5.0": Label("Standby facility 5", "Committed standby facility of USD 5m"),
    "0.0": Label("No standby facility", "No committed standby facility"),
    "10.0": Label("Standby facility 10", "Committed standby facility of USD 10m"),
}
POSITIONS: Final[dict[str, Label]] = {
    "secured_funding_payments": Label(
        "Securities window", "Secured funding payments due in the 11:00 securities window"
    ),
    "securities_deadline": Label("Securities deadline", "Securities deliveries due by 15:15"),
    "cash_deadline": Label("Cash deadline", "Cash payments due by the 18:45 cash deadline"),
}
"""Moment of the day at which a binding obligation fell due."""
ACTIONS: Final[dict[str, Label]] = {
    "borrow": Label("Borrow uncommitted", "Uncommitted incremental borrowing drawn"),
    "repay": Label("Repay borrowing", "Borrowing repaid to the repo lender"),
    "draw_standby": Label("Draw standby facility", "Committed standby facility drawn"),
    "repay_standby": Label("Repay standby facility", "Standby facility draws repaid"),
    "pledge_repo": Label("Pledge to repo pool", "Treasuries delivered to the repo pool"),
    "pledge_standby": Label("Pledge to standby pool", "Collateral delivered to the standby pool"),
    "pledge_independent_amount": Label(
        "Deliver independent amount", "Treasuries delivered as independent amount"
    ),
    "release_repo": Label("Release repo collateral", "Excess repo collateral released"),
    "release_standby": Label("Release standby collateral", "Excess standby collateral released"),
    "release_independent_amount": Label(
        "Release independent amount", "Excess independent amount released"
    ),
    "substitute": Label("Substitute collateral", "Pledged collateral exchanged for other"),
    "sell": Label("Sell securities", "Free securities sold for next-day settlement"),
    "unwind": Label("Withdraw pledged Treasuries", "Pledged Treasuries withdrawn and sold"),
}
"""Decisions recorded on a replayed day; a decision kind without a label stops the export."""
FUNDING_COORDINATES: Final[dict[str, Label]] = {
    "overnight_rollover": Label(
        "Overnight rollover on day 5", "Share of the overnight repo tranche the lender rolls"
    ),
    "repo_haircut": Label("Repo haircut", "Haircut on the Treasury repo pool from day 6"),
    "uncommitted_availability": Label(
        "Uncommitted borrowing", "Share of the uncommitted borrowing line available"
    ),
    "term_renewal": Label("Term repo renewal", "Whether the lender renews maturing term repo"),
    "ia_multiplier": Label(
        "Independent amount multiplier", "Multiple of the independent amount dealers require"
    ),
    "standby_limit": Label("Standby facility", "Limit of the committed standby facility"),
}
"""Coordinates of the funding lattice."""

# Plain helpers -----------------------------------------------------------------------------


def _map(value: object, where: str = "") -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SiteError(f"expected a mapping at {where or 'a record'}")
    return value


def _list(value: object, where: str = "") -> list[object]:
    if not isinstance(value, list):
        raise SiteError(f"expected a list at {where or 'a record'}")
    return value


def _num(value: object, where: str = "") -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SiteError(f"expected a number at {where or 'a record'}")
    return float(value)


def _int(value: object, where: str = "") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SiteError(f"expected an integer at {where or 'a record'}")
    return value


def _str(value: object, where: str = "") -> str:
    if not isinstance(value, str):
        raise SiteError(f"expected text at {where or 'a record'}")
    return value


def _at(record: object, path: str) -> object:
    """The value at a dotted path with ``[i]`` indexes, below a record."""
    current = record
    for part in path.replace("[", ".[").split("."):
        if not part:
            continue
        if part.startswith("["):
            current = _list(current, path)[int(part[1:-1])]
        else:
            current = _map(current, path).get(part)
    return current


def labelled(key: str, labels: Mapping[str, Label]) -> dict[str, str]:
    """The internal key beside its short label.

    Raises:
        SiteError: If the key has no label.
    """
    if key not in labels:
        raise SiteError(f"no label for {key!r}")
    return {"key": key, "label": labels[key].short}


def _text(value: float) -> str:
    return f"{value:g}" if value != int(value) else f"{value:.1f}"


class Source:
    """One record read through the site context, giving figures at its fields."""

    def __init__(self, context: SiteContext, file: str) -> None:
        self.file = file
        self.record = context.load(file)

    def get(self, path: str) -> object:
        """The value at a field."""
        return _at(self.record, path)

    def fig(
        self,
        path: str,
        unit: str,
        *,
        status: str = "computed",
        events: int | None = None,
        trials: int | None = None,
        note: str | None = None,
    ) -> dict[str, object]:
        """A figure of the number at a field."""
        raw = self.get(path)
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise SiteError(f"{self.file}: {path} is not a number")
        return figure(
            raw, unit, self.file, path, status=status, events=events, trials=trials, note=note
        )


def _fig(
    value: float | int | None,
    unit: str,
    file: str,
    path: str,
    *,
    status: str = "computed",
    events: int | None = None,
    trials: int | None = None,
    note: str | None = None,
) -> dict[str, object]:
    return figure(value, unit, file, path, status=status, events=events, trials=trials, note=note)


def para(text: str, **figures: dict[str, object]) -> dict[str, object]:
    """A paragraph whose ``{name}`` placeholders are figures.

    Raises:
        SiteError: If a placeholder has no figure or a figure no placeholder.
    """
    named = {name for name in figures}
    used = {part.split("}")[0] for part in text.split("{")[1:]}
    if named != used:
        raise SiteError(f"placeholders {sorted(used)} do not match figures {sorted(named)}")
    return {"text": text, "figures": dict(sorted(figures.items()))}


# Search records ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Search:
    """The current record of one published search, with its earlier record when it was
    repeated with the full scan."""

    target: str
    part: str
    file: str
    payload: Mapping[str, object]
    earlier_file: str | None
    earlier: Mapping[str, object] | None

    @property
    def configuration(self) -> str:
        """Configuration identifier."""
        return _str(self.payload.get("configuration"))

    @property
    def policy(self) -> str:
        """Policy key."""
        return _str(self.payload.get("policy"))

    @property
    def ramp(self) -> int:
        """Ramp length, business days."""
        return _int(self.payload.get("ramp_days"))

    @property
    def standby(self) -> float:
        """Standby limit, USD millions."""
        return _num(self.payload.get("standby_limit"))

    @property
    def funding(self) -> str:
        """Lattice key of the funding point without the standby limit."""
        return _str(self.payload.get("funding"))

    @property
    def terms(self) -> str:
        """Contract-term variant key."""
        return _str(self.payload.get("terms"))


def searches(context: SiteContext) -> list[Search]:
    """Every search of the published plan, in plan order, by its current record.

    Raises:
        SiteError: If a planned search has no published record.
    """
    names = sorted(p.stem for p in (context.root / REVERSE_DIR).glob("*.json") if p.is_file())
    by_target: dict[str, dict[str, tuple[str, Mapping[str, object]]]] = {}
    for name in names:
        file = f"{REVERSE_DIR}/{name}.json"
        payload = _map(_map(context.load(file)).get("payload"), file)
        slot = "current" if name.endswith(REPEAT_SUFFIX) else "base"
        by_target.setdefault(_str(payload.get("target")), {})[slot] = (file, payload)
    plan = _map(_map(context.load(PLAN)).get("payload"), PLAN)
    out: list[Search] = []
    for group in _list(_map(plan.get("plan")).get("groups")):
        for item in _list(_map(group).get("searches")):
            work = _map(item)
            target = _str(work.get("target"))
            found = by_target.get(target)
            if found is None or "base" not in found:
                raise SiteError(f"no published record for a planned search ({target})")
            base_file, base = found["base"]
            if "current" in found:
                file, payload = found["current"]
                out.append(Search(target, _str(work.get("part")), file, payload, base_file, base))
            else:
                out.append(Search(target, _str(work.get("part")), base_file, base, None, None))
    return out


def lattice_coordinates(funding: str, standby: float) -> dict[str, str]:
    """Coordinates of a funding-lattice point as level keys."""
    if not funding.startswith("lattice:"):
        raise SiteError(f"not a lattice point: {funding}")
    parts = dict(p.split("=") for p in funding.removeprefix("lattice:").split(":"))
    return {
        "overnight_rollover": parts["rho"],
        "repo_haircut": parts["h"],
        "uncommitted_availability": parts["k"],
        "term_renewal": "yes" if parts["renew"] == "1" else "no",
        "ia_multiplier": parts["m"],
        "standby_limit": _text(standby),
    }


def funding_label(coords: Mapping[str, str]) -> str:
    """Funding terms of a lattice point in plain words."""
    rollover = {
        "1.0": "Overnight repo fully rolled",
        "0.5": "Half of overnight repo rolled",
        "0.25": "A quarter of overnight repo rolled",
        "0.0": "Overnight repo not rolled",
    }[coords["overnight_rollover"]]
    haircut = f"repo haircut {float(coords['repo_haircut']) * 100:g}%"
    uncommitted = (
        "uncommitted borrowing available"
        if coords["uncommitted_availability"] == "1.0"
        else "no uncommitted borrowing"
    )
    renewal = "term repo renewed" if coords["term_renewal"] == "yes" else "term repo not renewed"
    multiplier = (
        "independent amount unchanged"
        if coords["ia_multiplier"] == "1.0"
        else "independent amount raised by half"
    )
    standby = (
        "no standby facility"
        if coords["standby_limit"] == "0.0"
        else f"standby facility USD {float(coords['standby_limit']):g}m"
    )
    return ", ".join((rollover, haircut, uncommitted, renewal, multiplier, standby))


def named_points(context: SiteContext) -> dict[str, str]:
    """Name of each named lattice point by its lattice key."""
    out: dict[str, str] = {}
    for item in _list(_map(context.load(LATTICE)).get("named_points"), LATTICE):
        point = _map(item)
        key = (
            f"lattice:rho={_text(_num(point['overnight_rollover']))}"
            f":h={_text(_num(point['repo_haircut']))}"
            f":k={_text(_num(point['uncommitted_availability']))}"
            f":renew={int(bool(point['term_renewal']))}"
            f":m={_text(_num(point['ia_multiplier']))}"
        )
        out[key] = _str(point["name"])
    return out


# Shock in financial terms ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Loadings:
    """Calibrated loadings of the zero-rate nodes on the three rate factors."""

    rows: tuple[tuple[float, float, float], ...]

    @classmethod
    def read(cls, context: SiteContext) -> Loadings:
        """The loadings of the committed parameter file."""
        rows = _list(_at(context.load(PARAMETERS), "factors.loadings"), PARAMETERS)
        out: list[tuple[float, float, float]] = []
        for row in rows:
            a, b, c = (_num(v) for v in _list(row))
            out.append((a, b, c))
        return cls(tuple(out))

    def move(self, node: int, moves: Mapping[str, object]) -> float:
        """Total move of a zero-rate node, decimal, for factor moves."""
        factors = (
            _num(moves.get("rate_factor_1")),
            _num(moves.get("rate_factor_2")),
            _num(moves.get("rate_factor_3")),
        )
        return math.fsum(a * f for a, f in zip(self.rows[node], factors, strict=True))


def direction_label(equity: float, rate_10y: float) -> str:
    """Direction of a shock in plain words, by the signs of its equity and 10-year moves."""
    parts = []
    if equity > 0:
        parts.append("Equities rise")
    elif equity < 0:
        parts.append("Equities fall")
    if rate_10y > 0:
        parts.append("rates rise")
    elif rate_10y < 0:
        parts.append("rates fall")
    if not parts:
        return "No market move"
    text = ", ".join(parts)
    return text[0].upper() + text[1:]


def shock_block(
    search: Search, block: str, loadings: Loadings, *, check_short_end: bool
) -> dict[str, object]:
    """The total market move of a reported failing shock in financial terms."""
    point = _map(search.payload.get(block))
    moves = _map(point.get("moves"))
    base = f"payload.{block}.moves"
    rate_note = f"{base} x loadings"
    short = loadings.move(NODE_3M, moves)
    if check_short_end:
        published = _num(search.payload.get("short_end_move"))
        if abs(published - short) > MOVE_TOLERANCE:
            raise SiteError(f"{search.file}: 3-month move differs from the published one")
    rate_10y = loadings.move(NODE_10Y, moves)
    equity = _num(moves.get("equity"))
    return {
        "direction": direction_label(equity, rate_10y),
        "equity": _fig(equity, "share", search.file, f"{base}.equity"),
        "rate3m": _fig(short, "rate", search.file, rate_note),
        "rate10y": _fig(rate_10y, "rate", search.file, rate_note),
    }


def binding_block(search: Search, block: str) -> dict[str, object]:
    """The obligation that could not be met at a reported failing shock."""
    base = f"payload.{block}.binding"
    binding = _map(_at(search.payload, f"{block}.binding"))
    return {
        "obligation": labelled(_str(binding.get("obligation")), OBLIGATIONS),
        "counterparty": labelled(_str(binding.get("counterparty")), COUNTERPARTIES),
        "day": _fig(_int(binding.get("day")), "days", search.file, f"{base}.day"),
        "unmet": _fig(
            _num(binding.get("unmet_amount")), "usd_m", search.file, f"{base}.unmet_amount"
        ),
    }


def outcome_key(search: Search) -> str:
    """Outcome of a search in the terms of the view."""
    outcome = _str(search.payload.get("outcome"))
    if outcome in ("flat_path_failure", "no_failure_found"):
        return outcome
    if outcome != "failure_found":
        raise SiteError(f"{search.file}: unknown outcome {outcome}")
    if search_unconverged(search.payload):
        return "unconverged"
    if search.payload.get("least_severe_economic") is None:
        return "numerical_only"
    return "failure_found"


def result_block(
    search: Search, loadings: Loadings, replays: Mapping[str, Mapping[str, str]]
) -> dict[str, object]:
    """The published result of one search at one funding point."""
    key = outcome_key(search)
    out: dict[str, object] = {
        "outcome": labelled(key, OUTCOMES),
    }
    method = _str(_at(search.payload, "method.used"))
    if key != "flat_path_failure" and method != "probe_bisect":
        out["method"] = labelled(method, METHODS)
    file = search.file
    if key == "failure_found":
        out["severity"] = _fig(
            _num(_at(search.payload, "least_severe_economic.severity")),
            "severity",
            file,
            "payload.least_severe_economic.severity",
        )
        out["binding"] = binding_block(search, "least_severe_economic")
        candidate_econ = _map(search.payload.get("candidate")).get("numerical_scale") is False
        out["shock"] = shock_block(
            search, "least_severe_economic", loadings, check_short_end=candidate_econ
        )
    elif key == "unconverged":
        out["severity"] = _fig(
            _num(_at(search.payload, "candidate.severity")),
            "severity",
            file,
            "payload.candidate.severity",
            status="unconverged",
            note="Last failure found before the search stopped; no least severe shock stated",
        )
        out["binding"] = binding_block(search, "candidate")
        out["shock"] = shock_block(search, "candidate", loadings, check_short_end=True)
    elif key == "numerical_only":
        out["negligibleSeverity"] = _fig(
            _num(_at(search.payload, "candidate.severity")),
            "severity",
            file,
            "payload.candidate.severity",
            note="Severity of a negligible failure, below one US dollar",
        )
    elif key == "flat_path_failure":
        binding = _map(_at(search.payload, "candidate.binding"))
        out["binding"] = {
            "obligation": labelled(_str(binding.get("obligation")), OBLIGATIONS),
            "counterparty": labelled(_str(binding.get("counterparty")), COUNTERPARTIES),
            "day": _fig(_int(binding.get("day")), "days", file, "payload.candidate.binding.day"),
        }
    if search.earlier is not None and search.earlier_file is not None:
        out["earlier"] = earlier_block(search)
    if search.target in replays:
        out["replay"] = dict(replays[search.target])
    return out


def earlier_block(search: Search) -> dict[str, object]:
    """The earlier result of a search repeated with the full scan."""
    earlier = search.earlier
    file = search.earlier_file
    if earlier is None or file is None:
        raise SiteError("no earlier result")
    shadow = Search(search.target, search.part, file, earlier, None, None)
    out: dict[str, object] = {"outcome": labelled(outcome_key(shadow), OUTCOMES)}
    economic = earlier.get("least_severe_economic")
    if economic:
        out["economicSeverity"] = _fig(
            _num(_map(economic).get("severity")),
            "severity",
            file,
            "payload.least_severe_economic.severity",
        )
    return out


# Replays -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Pick:
    """A reported failing shock chosen for a replay, and why."""

    id: str
    title: str
    search: Search
    block: str


def replay_picks(found: Sequence[Search]) -> list[Pick]:
    """The failing shocks replayed for the view, chosen by fixed rules."""
    frontier = [
        s
        for s in found
        if _is_frontier(s) and s.policy == "waterfall" and outcome_key(s) == "failure_found"
    ]

    def severity(s: Search) -> tuple[float, str]:
        return (_num(_at(s.payload, "least_severe_economic.severity")), s.target)

    frontier.sort(key=severity)
    picks = [
        Pick(
            "waterfall-least",
            "Waterfall: least severe failing shock on the frontier",
            frontier[0],
            "least_severe_economic",
        ),
        Pick(
            "waterfall-most",
            "Waterfall: largest of the least severe shocks on the frontier",
            frontier[-1],
            "least_severe_economic",
        ),
    ]
    flat = sorted(
        (
            s
            for s in found
            if _is_frontier(s) and s.policy == "buffer" and outcome_key(s) == "flat_path_failure"
        ),
        key=lambda s: s.target,
    )
    picks.append(Pick("buffer-flat", "Buffer: failure with no market shock", flat[0], "candidate"))
    levered = sorted(
        (
            s
            for s in found
            if s.part in NAMED_PARTS
            and s.configuration == "lev64-cash10"
            and s.policy == "buffer"
            and s.ramp == FRONTIER_RAMP
            and outcome_key(s) == "failure_found"
        ),
        key=severity,
    )
    if levered:
        picks.append(
            Pick(
                "leverage64-buffer",
                "Leverage 6.4x, buffer: least severe failing shock found",
                levered[0],
                "least_severe_economic",
            )
        )
    return picks


def _is_frontier(search: Search) -> bool:
    return (
        search.part in FRONTIER_PARTS
        and search.configuration == FRONTIER_CONFIGURATION
        and search.ramp == FRONTIER_RAMP
        and search.policy in FRONTIER_POLICIES
        and search.terms == "reference"
    )


def replay(context: SiteContext, pick: Pick) -> dict[str, object]:
    """The day-by-day ledger of a reported failing shock, replayed through the event engine
    and checked against its published failure record.

    Raises:
        SiteError: If the replay does not reproduce the published failure exactly.
    """
    from marginbound.institution.opening import open_institution
    from marginbound.simulation.records import PathStatus
    from marginbound.simulation.standard import run_standard
    from marginbound.stress.cells import Cell
    from marginbound.stress.runner import PATH_OPTIONS, resolve_cell
    from marginbound.stress.scenarios import StudyResolver

    point = _map(pick.search.payload.get(pick.block))
    binding = _map(point.get("binding"))
    cell = Cell.from_key(_str(point.get("cell")))
    inputs = resolve_cell(StudyResolver.from_root(context.root), cell)
    if inputs.scenario is None:
        raise SiteError(f"{pick.search.file}: the replayed case is not a deterministic shock")
    states = list(inputs.scenario)
    opened = open_institution(inputs.configuration, inputs.parameters)
    record = run_standard(opened, states, inputs.conditions, inputs.policy(), PATH_OPTIONS)
    failure = record.failure
    expected = (
        PathStatus.LIQUIDITY_FAILURE,
        _int(binding.get("day")),
        _str(binding.get("obligation")),
        _str(binding.get("counterparty")),
        _num(binding.get("amount")),
        _num(binding.get("unmet_amount")),
        _num(binding.get("nav_at_failure")),
    )
    found = (
        record.status,
        None if failure is None else failure.day,
        None if failure is None else failure.kind.value,
        None if failure is None else failure.counterparty,
        None if failure is None else failure.amount,
        None if failure is None else failure.unmet_amount,
        None if failure is None else failure.nav,
    )
    if found != expected or failure is None:
        raise SiteError(f"{pick.search.file}: the replay does not match the published failure")
    file = pick.search.file
    field = "replay"
    opening_equity = states[0].equity_index
    days: list[dict[str, object]] = []
    for daily in record.daily:
        if daily.day > failure.day:
            break
        state = states[daily.day]
        due = [o for o in record.obligations if o.obligation.day == daily.day]
        days.append(
            {
                "day": _fig(daily.day, "days", file, field),
                "freeCash": _fig(daily.free_cash, "usd_m", file, field),
                "nav": _fig(daily.nav, "usd_m", file, field),
                "equityChange": _fig(
                    state.equity_index / opening_equity - 1.0, "share", file, field
                ),
                "rate3m": _fig(state.node_rates[NODE_3M], "rate", file, field),
                "rate5y": _fig(state.node_rates[NODE_5Y], "rate", file, field),
                "rate10y": _fig(state.node_rates[NODE_10Y], "rate", file, field),
                "obligations": [
                    {
                        "kind": labelled(o.obligation.kind.value, OBLIGATIONS),
                        "counterparty": labelled(o.obligation.counterparty, COUNTERPARTIES),
                        "amount": _fig(o.original_amount, "usd_m", file, field),
                        "met": o.status.value == "paid",
                    }
                    for o in due
                    if o.original_amount > 0.0
                ],
                "decisions": [
                    labelled(kind, ACTIONS)
                    for kind in sorted(
                        {a.kind for a in record.actions if a.day == daily.day and a.accepted}
                    )
                ],
                "failureDay": daily.failure_day,
            }
        )
    return {
        "key": pick.id,
        "label": pick.title,
        "fund": labelled(pick.search.configuration, FUNDS),
        "policy": labelled(pick.search.policy, POLICY_LABELS),
        "funding": {
            "key": f"{pick.search.funding}|standby={_text(pick.search.standby)}",
            "label": funding_label(lattice_coordinates(pick.search.funding, pick.search.standby)),
        },
        "ramp": labelled(str(pick.search.ramp), RAMP_LABELS),
        "statement": (
            "Replayed from the published case; the failure day, obligation, counterparty, "
            "amount, unmet amount and NAV at failure equal the published record exactly."
        ),
        "failure": {
            "day": _fig(failure.day, "days", file, f"payload.{pick.block}.binding.day"),
            "obligation": labelled(failure.kind.value, OBLIGATIONS),
            "counterparty": labelled(failure.counterparty, COUNTERPARTIES),
            "amount": _fig(failure.amount, "usd_m", file, f"payload.{pick.block}.binding.amount"),
            "unmet": _fig(
                failure.unmet_amount, "usd_m", file, f"payload.{pick.block}.binding.unmet_amount"
            ),
            "freeCash": _fig(failure.free_cash, "usd_m", file, field),
            "freeInventory": _fig(failure.free_inventory_value, "usd_m", file, field),
            "nav": _fig(failure.nav, "usd_m", file, f"payload.{pick.block}.binding.nav_at_failure"),
        },
        "severity": _fig(
            _num(point.get("severity")), "severity", file, f"payload.{pick.block}.severity"
        ),
        "days": days,
    }


# Reverse dataset ---------------------------------------------------------------------------


def reverse_dataset(context: SiteContext) -> dict[str, object]:
    """Least-severe failing shocks found, frontiers, named points, audit and replays."""
    found = searches(context)
    loadings = Loadings.read(context)
    picks = replay_picks(found)
    replayed = [replay(context, pick) for pick in picks]
    replay_ids = {pick.search.target: {"key": pick.id, "label": pick.title} for pick in picks}
    names = named_points(context)
    return {
        "statements": {
            "wording": (
                "Each result is the least severe failing shock found by the search at the "
                "search resolution; never a minimum or a guarantee."
            ),
            "noFailure": (
                "No failure found within the searched range never means the fund cannot fail."
            ),
            "conditioning": (
                "Results are for a synthetic fund under stated assumptions, over 30 business "
                "days, in USD millions."
            ),
            "severity": (
                "Severity measures the size of a combined equity and interest-rate move "
                "against typical market moves of the same length; larger is more extreme."
            ),
            "funding": (
                "Funding terms are not part of severity: each funding point has a separate "
                "least severe failing shock."
            ),
            "negligible": (
                "A failure below one US dollar is shown as a negligible failure and counted "
                "apart, but remains a contractual failure."
            ),
        },
        "domain": domain_block(context, found),
        "fundingCoordinates": funding_coordinates(context),
        "frontier": frontier_block(context, found, loadings, replay_ids, names),
        "namedPoints": named_block(found, loadings, replay_ids, names),
        "coverage": coverage_block(found),
        "outcomes": outcomes_block(context),
        "audit": audit_block(context, found),
        "replays": replayed,
    }


def domain_block(context: SiteContext, found: Sequence[Search]) -> dict[str, object]:
    """Domain and resolution of the search in plain words with their figures."""
    by_sobol: dict[int, Search] = {}
    for search in found:
        if search.payload.get("outcome") == "flat_path_failure":
            continue
        sobol = _int(_at(search.payload, "directions.sobol"))
        by_sobol.setdefault(sobol, search)
    small, large = by_sobol[min(by_sobol)], by_sobol[max(by_sobol)]
    head = Source(context, HEADLINE)
    lattice = Source(context, LATTICE)

    def directions(search: Search, part: str = "total") -> dict[str, object]:
        return _fig(
            _int(_at(search.payload, f"directions.{part}")),
            "count",
            search.file,
            f"payload.directions.{part}",
        )

    for search in (small, large):
        parts = [
            _int(_at(search.payload, f"directions.{k}")) for k in ("sobol", "axes", "diagonals")
        ]
        if sum(parts) != _int(_at(search.payload, "directions.total")):
            raise SiteError(f"{search.file}: the direction counts do not add up to the total")
    if [_int(_at(small.payload, f"directions.{k}")) for k in ("axes", "diagonals")] != [
        _int(_at(large.payload, f"directions.{k}")) for k in ("axes", "diagonals")
    ]:
        raise SiteError("the two search sets differ in their single-factor and all-factor moves")

    def overstatement(search: Search) -> dict[str, object]:
        return _fig(
            _num(_at(search.payload, "resolution.overstatement_fraction")),
            "share",
            search.file,
            "payload.resolution.overstatement_fraction",
        )

    return {
        "text": [
            para(
                "The search looks for the least severe combined move in equities and "
                "interest rates that causes a failure, phased in from day {onset} and then "
                "held, up to a severity of {radius}.",
                onset=lattice.fig("onset_day", "days"),
                radius=_fig(
                    _num(_at(small.payload, "domain.radius")),
                    "severity",
                    small.file,
                    "payload.domain.radius",
                ),
            ),
            para(
                "Most searches try {small} directions of move: {smallSpread} spread evenly "
                "over every combination of equity and interest-rate moves, plus {single} "
                "along a single risk factor, up or down, and {joint} with all four risk "
                "factors (three for interest rates, one for equities) moving by the same "
                "standardised size, in every mix of up and down. The named funding points "
                "of the reference fund under the three selling policies with five-day "
                "phasing try {large}: {largeSpread} spread evenly plus the same {single} and "
                "{joint}.",
                small=directions(small),
                large=directions(large),
                smallSpread=directions(small, "sobol"),
                largeSpread=directions(large, "sobol"),
                single=directions(small, "axes"),
                joint=directions(small, "diagonals"),
            ),
            para(
                "Between tried directions, the least severe shock found can overstate the "
                "least severe failing shock by up to {small} with the smaller set and {large} "
                "with the larger set, if failure grows steadily with severity.",
                small=overstatement(small),
                large=overstatement(large),
            ),
            para(
                "Along a direction, severity is narrowed to {radial}; a failing range "
                "narrower than {step} along one direction can be missed.",
                radial=_fig(
                    _num(_at(small.payload, "resolution.radial")),
                    "severity",
                    small.file,
                    "payload.resolution.radial",
                ),
                step=_fig(
                    _num(_at(small.payload, "resolution.scan_step")),
                    "severity",
                    small.file,
                    "payload.resolution.scan_step",
                ),
            ),
        ],
        "radius": _fig(
            _num(_at(small.payload, "domain.radius")),
            "severity",
            small.file,
            "payload.domain.radius",
        ),
        "searches": head.fig(f"{LSS}.pooled_audit.searches", "count"),
        "directions": {
            name: {
                "total": directions(search),
                "spread": directions(search, "sobol"),
                "singleFactor": directions(search, "axes"),
                "allFactors": directions(search, "diagonals"),
            }
            for name, search in (("small", small), ("large", large))
        },
    }


def funding_coordinates(context: SiteContext) -> list[dict[str, object]]:
    """The six funding coordinates with their levels as figures."""
    lattice = Source(context, LATTICE)
    units = {
        "overnight_rollover": "share",
        "repo_haircut": "share",
        "uncommitted_availability": "share",
        "ia_multiplier": "ratio",
        "standby_limit": "usd_m",
    }
    out: list[dict[str, object]] = []
    for name, label in FUNDING_COORDINATES.items():
        levels = _list(lattice.get(f"levels.{name}"), name)
        rows: list[dict[str, object]] = []
        for index, level in enumerate(levels):
            path = f"levels.{name}[{index}]"
            if isinstance(level, bool):
                rows.append(
                    {
                        "key": "yes" if level else "no",
                        "label": "Renewed" if level else "Not renewed",
                    }
                )
                continue
            key = _text(_num(level))
            rows.append(
                {
                    "key": key,
                    "label": _level_label(name, _num(level)),
                    "value": lattice.fig(path, units[name]),
                }
            )
        out.append({"key": name, "label": label.short, "description": label.long, "levels": rows})
    return out


def _level_label(name: str, value: float) -> str:
    if name == "standby_limit":
        return "None" if value == 0 else f"USD {value:g}m"
    if name == "ia_multiplier":
        return f"{value:g}x"
    if name == "uncommitted_availability":
        return "Available" if value == 1 else "Withdrawn"
    return f"{value * 100:g}%"


def frontier_block(
    context: SiteContext,
    found: Sequence[Search],
    loadings: Loadings,
    replays: Mapping[str, Mapping[str, str]],
    names: Mapping[str, str],
) -> dict[str, object]:
    """The two lattice-wide frontiers of the reference fund, point by point.

    Raises:
        SiteError: If a frontier does not hold 192 points or its outcome counts differ from
            the headline record.
    """
    head = Source(context, HEADLINE)
    points: dict[str, dict[str, object]] = {}
    for search in found:
        if not _is_frontier(search):
            continue
        coords = lattice_coordinates(search.funding, search.standby)
        key = f"{search.funding}|standby={_text(search.standby)}"
        point = points.setdefault(
            key,
            {
                "key": key,
                "label": funding_label(coords),
                "levels": [coords[name] for name in FUNDING_COORDINATES],
                "named": labelled(names[search.funding], FUNDING)
                if search.funding in names
                else None,
                "results": {},
            },
        )
        results = _map(point["results"])
        if search.policy in results:
            raise SiteError(f"two frontier searches at {key} for {search.policy}")
        point["results"] = {**results, search.policy: result_block(search, loadings, replays)}
    rows = [points[k] for k in sorted(points)]
    summaries: dict[str, object] = {}
    for policy in FRONTIER_POLICIES:
        base = f"{LSS}.frontiers.{policy}"
        counted = Counter(
            _str(_map(_map(_map(r["results"])[policy])["outcome"])["key"]) for r in rows
        )
        published = _map(head.get(f"{base}.by_outcome"))
        failing = counted["failure_found"] + counted["numerical_only"] + counted["unconverged"]
        check = {
            "failure_found": failing,
            "flat_path_failure": counted["flat_path_failure"],
            "no_failure_found": counted["no_failure_found"],
        }
        for name, value in published.items():
            if check[name] != value:
                raise SiteError(f"frontier {policy}: {name} differs from the headline record")
        summaries[policy] = frontier_summary(context, policy, len(rows))
    if len(rows) != _int(head.get(f"{LSS}.frontiers.waterfall.points")):
        raise SiteError("the frontier does not hold every lattice point")
    return {
        "fund": labelled(FRONTIER_CONFIGURATION, FUNDS),
        "ramp": labelled(str(FRONTIER_RAMP), RAMP_LABELS),
        "policies": [labelled(p, POLICY_LABELS) for p in FRONTIER_POLICIES],
        "summary": summaries,
        "points": rows,
    }


def frontier_summary(context: SiteContext, policy: str, points: int) -> dict[str, object]:
    """Counts and least-severe statistics of one frontier, from the headline record."""
    head = Source(context, HEADLINE)
    base = f"{LSS}.frontiers.{policy}"
    outcomes = _map(head.get(f"{base}.by_outcome"))
    total = _int(head.get(f"{base}.points"))

    def count(path: str) -> dict[str, object]:
        value = head.get(path)
        return head.fig(path, "count", events=_int(value), trials=total)

    stats = f"{base}.least_severe_found.least_severe_economic"
    out: dict[str, object] = {
        "points": head.fig(f"{base}.points", "count"),
        "failureFound": count(f"{base}.by_outcome.failure_found")
        if "failure_found" in outcomes
        else _fig(0, "count", HEADLINE, f"{base}.by_outcome", events=0, trials=total),
        "flatPathFailure": count(f"{base}.by_outcome.flat_path_failure"),
        "noFailureFound": count(f"{base}.by_outcome.no_failure_found"),
        "economic": count(f"{base}.failures_found.economic"),
        "negligibleOnly": count(
            f"{base}.failures_found.numerical_scale_without_economic_statement"
        ),
        "negligibleOnlyFullScan": count(
            f"{base}.failures_found.numerical_scale_without_economic_statement_full_scan"
        ),
        "unconverged": count(f"{base}.unconverged"),
        "converged": count(f"{stats}.count"),
    }
    if _int(head.get(f"{stats}.count")) > 0:
        out["median"] = head.fig(f"{stats}.median_across_points", "severity")
        out["smallest"] = head.fig(f"{stats}.smallest_across_points", "severity")
        out["largest"] = head.fig(f"{stats}.largest_across_points", "severity")
    else:
        note = "No economically significant failure found at any funding point"
        for name in ("median", "smallest", "largest"):
            out[name] = _fig(
                None,
                "severity",
                HEADLINE,
                f"{stats}.{name}_across_points",
                status="not_applicable",
                note=note,
            )
    if points != total:
        raise SiteError(f"frontier {policy}: {points} points against {total} published")
    return out


def named_block(
    found: Sequence[Search],
    loadings: Loadings,
    replays: Mapping[str, Mapping[str, str]],
    names: Mapping[str, str],
) -> list[dict[str, object]]:
    """Every search at a named funding point, grouped by configuration, policy, phasing and
    standby limit, in plan order."""
    groups: dict[str, dict[str, object]] = {}
    for search in found:
        if search.part not in NAMED_PARTS or _is_frontier(search):
            continue
        standby = _text(search.standby)
        key = f"{search.configuration}|{search.policy}|{search.ramp}|{standby}"
        group = groups.setdefault(
            key,
            {
                "key": key,
                "label": ", ".join(
                    (
                        FUNDS[search.configuration].short,
                        POLICY_LABELS[search.policy].short,
                        RAMP_LABELS[str(search.ramp)].short.lower(),
                        STANDBY_LABELS[standby].short.lower(),
                    )
                ),
                "fund": labelled(search.configuration, FUNDS),
                "policy": labelled(search.policy, POLICY_LABELS),
                "ramp": labelled(str(search.ramp), RAMP_LABELS),
                "standby": labelled(standby, STANDBY_LABELS),
                "points": [],
            },
        )
        points = _list(group["points"])
        points.append(
            {
                "point": labelled(names[search.funding], FUNDING),
                "result": result_block(search, loadings, replays),
            }
        )
    return list(groups.values())


NOT_SEARCHED: Final = (
    "Not searched: the published searches cover this fund, policy and phasing only at "
    "other combinations. No result is estimated or filled."
)
NOT_LATTICE: Final = (
    "Searched at the four named funding points only; the full set of 192 funding points "
    "was searched for the reference fund under the waterfall and buffer policies with "
    "five-day phasing."
)


def coverage_block(found: Sequence[Search]) -> list[dict[str, object]]:
    """Which fund, policy and phasing combinations were searched, and how widely."""
    searched: dict[tuple[str, str, int], set[float]] = {}
    for search in found:
        if search.part in NAMED_PARTS:
            searched.setdefault((search.configuration, search.policy, search.ramp), set()).add(
                search.standby
            )
    out: list[dict[str, object]] = []
    for configuration in STUDY_CONFIGURATIONS:
        for policy in POLICIES:
            for ramp in RAMPS:
                standby = searched.get((configuration, policy, ramp))
                lattice = (
                    configuration == FRONTIER_CONFIGURATION
                    and policy in FRONTIER_POLICIES
                    and ramp == FRONTIER_RAMP
                )
                row: dict[str, object] = {
                    "fund": labelled(configuration, FUNDS),
                    "policy": labelled(policy, POLICY_LABELS),
                    "ramp": labelled(str(ramp), RAMP_LABELS),
                    "status": "computed" if standby else "not_computed",
                    "allFundingPoints": lattice,
                    "standby": [labelled(_text(s), STANDBY_LABELS) for s in sorted(standby or ())],
                }
                if not standby:
                    row["reason"] = NOT_SEARCHED
                elif not lattice:
                    row["reason"] = NOT_LATTICE
                if standby and policy == "rolling_horizon" and len(standby) == 1:
                    row["reason"] = (
                        "Searched at the four named funding points with the standby facility "
                        "of USD 5m only; without the facility the optimising policy was not "
                        "searched."
                    )
                out.append(row)
    return out


def outcomes_block(context: SiteContext) -> dict[str, object]:
    """Outcomes of every published search."""
    head = Source(context, HEADLINE)
    total = _int(head.get(f"{LSS}.pooled_audit.searches"))

    def count(path: str) -> dict[str, object]:
        return head.fig(path, "count", events=_int(head.get(path)), trials=total)

    return {
        "searches": head.fig(f"{LSS}.pooled_audit.searches", "count"),
        "failureFound": count(f"{LSS}.outcomes.failure_found"),
        "flatPathFailure": count(f"{LSS}.outcomes.flat_path_failure"),
        "noFailureFound": count(f"{LSS}.outcomes.no_failure_found"),
        "fellBack": count(f"{LSS}.fell_back"),
        "unconverged": count(f"{LSS}.unconverged"),
        "repeated": count(f"{LSS}.repeated_with_full_scan"),
    }


def audit_block(context: SiteContext, found: Sequence[Search]) -> dict[str, object]:
    """The audit of the search's assumption, pooled and by family, and what the searches
    repeated with the full scan found."""
    audit = Source(context, AUDIT)
    head = Source(context, HEADLINE)
    family_index = None
    for index, item in enumerate(_list(audit.get("payload.concentration.by_family"))):
        if _int(_map(item).get("violations")) > 0:
            if family_index is not None:
                raise SiteError("violations in more than one family")
            family_index = index
    if family_index is None:
        raise SiteError("no family with a violation")
    family = f"payload.concentration.by_family[{family_index}]"
    family_row = _map(audit.get(family))
    repeated = _list(audit.get("payload.repetition.searches"))
    any_counts = Counter(_str(_at(item, "least_severe.comparison")) for item in repeated)
    economic_counts = Counter(
        _str(_at(item, "least_severe_economic.comparison")) for item in repeated
    )
    total_repeated = len(repeated)
    no_failure = [s for s in found if s.payload.get("outcome") == "no_failure_found"]
    on_assumption = sum(1 for s in no_failure if _at(s.payload, "method.used") == "probe_bisect")
    field_any = "payload.repetition.searches[].least_severe.comparison"
    field_econ = "payload.repetition.searches[].least_severe_economic.comparison"

    def compared(counts: Counter[str], name: str, field: str) -> dict[str, object]:
        return _fig(
            counts.get(name, 0),
            "count",
            AUDIT,
            field,
            events=counts.get(name, 0),
            trials=total_repeated,
        )

    unknown = (set(any_counts) | set(economic_counts)) - set(COMPARISONS)
    if unknown:
        raise SiteError(f"unlabelled comparisons {sorted(unknown)}")
    return {
        "assumption": (
            "The directional search assumes that once a shock causes failure, a larger "
            "shock in the same direction also does. Each search checks eight directions at "
            "every severity step."
        ),
        "pooled": {
            "searches": audit.fig("payload.audit.searches", "count"),
            "directions": audit.fig("payload.audit.directions", "count"),
            "violations": audit.fig("payload.audit.violations", "count"),
            "searchesWithViolation": audit.fig(
                "payload.audit.searches_with_violation",
                "count",
                events=_int(audit.get("payload.audit.searches_with_violation")),
                trials=_int(audit.get("payload.audit.searches")),
            ),
            "upperBound": audit.fig(
                "payload.audit.violation_rate_upper_bound",
                "rate",
                note="One-sided 95% upper bound on the share of directions breaking the assumption",
            ),
        },
        "family": {
            "fund": labelled(_str(family_row.get("configuration")), FUNDS),
            "policy": labelled(_str(family_row.get("policy")), POLICY_LABELS),
            "ramp": labelled(str(_int(family_row.get("ramp_days"))), RAMP_LABELS),
            "searches": audit.fig(f"{family}.searches", "count"),
            "directions": audit.fig(f"{family}.directions", "count"),
            "violations": audit.fig(f"{family}.violations", "count"),
            "upperBound": audit.fig(f"{family}.violation_rate_upper_bound", "rate"),
            "statement": (
                "Every direction breaking the assumption lies in this group of searches, "
                "so the pooled bound is lower than the bound where the breaks occur."
            ),
        },
        "repeated": {
            "searches": _fig(total_repeated, "count", AUDIT, "payload.repetition.searches"),
            "statement": (
                "Searches in the funding-point groups where the assumption broke were "
                "repeated with the full scan, with earlier results kept alongside. The two "
                "methods disagree in both directions, and neither dominates."
            ),
            "anyFailure": [
                {
                    "key": name,
                    "label": COMPARISONS[name],
                    "count": compared(any_counts, name, field_any),
                }
                for name in COMPARISONS
                if name in any_counts
            ],
            "economicFailure": [
                {
                    "key": name,
                    "label": COMPARISONS[name],
                    "count": compared(economic_counts, name, field_econ),
                }
                for name in COMPARISONS
                if name in economic_counts
            ],
        },
        "noFailureOnAssumption": _fig(
            on_assumption,
            "count",
            REVERSE_DIR,
            "payload.outcome == no_failure_found and payload.method.used == probe_bisect",
            events=on_assumption,
            trials=len(no_failure),
            note="No failure found results that rest on the assumption",
        ),
        "noFailureFound": head.fig(f"{LSS}.outcomes.no_failure_found", "count"),
        "exploratory": (
            "This analysis of the assumption was made after results were seen and is "
            "exploratory. The resolution bounds do not cover failures missed when the "
            "assumption does not hold."
        ),
        "limit24": {
            "count": head.fig(
                f"{LSS}.frontiers.waterfall.failures_found."
                "numerical_scale_without_economic_statement_full_scan",
                "count",
            ),
            "statement": (
                "At these waterfall funding points the least severe failure found is a "
                "negligible failure and no economically significant failure is stated. A "
                "full scan stops at the first severity at which any direction fails, so no "
                "economically significant failure further out was searched for. This is a "
                "limit of these results, not a statement that none exists."
            ),
        },
    }


COMPARISONS: Final[dict[str, str]] = {
    "smaller": "Full scan found a less severe failure",
    "found only by the full scan": "Failure found only by the full scan",
    "equal": "Same result",
    "larger": "Full scan found a more severe failure",
    "found only by probe and bisect": "Failure found only by the earlier search",
    "no failure found by either": "No failure found by either",
}
"""Comparison of a repeated search's result with its earlier result."""


# Methodology -------------------------------------------------------------------------------


def methodology_dataset(context: SiteContext) -> dict[str, object]:
    """Plain financial text blocks of the methodology view."""
    ref = Source(context, REFERENCE)
    lattice = Source(context, LATTICE)
    head = Source(context, HEADLINE)
    params = Source(context, PARAMETERS)
    sessions = Source(context, SESSIONS)
    sample = Source(context, SAMPLE)
    publication = Source(context, PUBLICATION)
    audit = Source(context, AUDIT)
    treasuries = sum(
        _num(_map(t).get("opening_market_value")) for t in _list(ref.get("treasuries"))
    )
    equity = _num(ref.get("equity.opening_market_value"))
    cash = _num(ref.get("opening_cash"))
    repo = sum(_num(_map(t).get("principal")) for t in _list(ref.get("repo.tranches")))
    nav = cash + treasuries + equity - repo
    assets = cash + treasuries + equity
    nav_field = (
        "opening_cash + treasuries[].opening_market_value + equity.opening_market_value "
        "- repo.tranches[].principal"
    )
    nav_fig = _fig(nav, "usd_m", REFERENCE, nav_field)
    solvency = solvency_counts(context)
    blocks = [
        {
            "key": "synthetic_fund",
            "heading": "A synthetic fund",
            "paragraphs": [
                para(
                    "The fund is invented for analysis: net asset value of {nav}, balance-sheet "
                    "leverage of {leverage} in the reference configuration, followed over "
                    "{horizon}. No result describes an actual fund.",
                    nav=nav_fig,
                    leverage=_fig(
                        assets / nav,
                        "ratio",
                        REFERENCE,
                        f"({nav_field} + repo.tranches[].principal) / NAV",
                    ),
                    horizon=ref.fig("time.horizon_days", "days"),
                ),
                para(
                    "At the opening the fund holds Treasury notes of {treasuries}, an equity "
                    "portfolio of {equity} and free cash of {cash}, with repo borrowing of "
                    "{repo} against part of the Treasuries.",
                    treasuries=_fig(
                        treasuries, "usd_m", REFERENCE, "treasuries[].opening_market_value"
                    ),
                    equity=ref.fig("equity.opening_market_value", "usd_m"),
                    cash=ref.fig("opening_cash", "usd_m"),
                    repo=_fig(repo, "usd_m", REFERENCE, "repo.tranches[].principal"),
                ),
                para(
                    "Dealer A and Dealer B each face the fund in a short equity-index forward "
                    "and a pay-fixed interest-rate swap under one netting agreement, with "
                    "daily cash variation margin."
                ),
                para(
                    "A synthetic fund lets every contract, funding line and decision rule be "
                    "stated in full and changed one at a time. Contract, funding, liquidation "
                    "and credit terms are assumptions; market behaviour is estimated from "
                    "public data."
                ),
                para(
                    "Other configurations raise leverage to {lev24}, {lev44} or {lev64} with "
                    "repo-financed Treasuries hedged by more swaps, or change the opening free "
                    "cash to {cash5} or {cash20}, with net asset value unchanged.",
                    lev24=_leverage(context, "lev24-cash10"),
                    lev44=_leverage(context, "lev44-cash10"),
                    lev64=_leverage(context, "lev64-cash10"),
                    cash5=Source(context, "config/grid/lev14-cash5.json").fig(
                        "opening_cash", "usd_m"
                    ),
                    cash20=Source(context, "config/grid/lev14-cash20.json").fig(
                        "opening_cash", "usd_m"
                    ),
                ),
            ],
        },
        {
            "key": "failure",
            "heading": "Liquidity failure is not insolvency",
            "paragraphs": [
                para(
                    "A liquidity failure is a contractual payment or collateral delivery the "
                    "fund cannot make in full at the deadline from resources already "
                    "settled. The shortfall at that moment is the unmet amount."
                ),
                para(
                    "Insolvency is net asset value at or below zero at a daily close and is "
                    "recorded separately. After a liquidity failure nothing further settles "
                    "in that trial."
                ),
                para(
                    "In all {cases} modelled cases with failures, every failing trial had "
                    "positive net asset value at the moment of failure: the fund failed on "
                    "liquidity while solvent.",
                    cases=solvency,
                ),
                para(
                    "A failure with an unmet amount below {threshold} (about one US dollar) "
                    "is shown as a negligible failure and counted apart. The contractual "
                    "definition of failure is unchanged.",
                    threshold=audit.fig("payload.repetition.numerical_unmet_below", "usd_m"),
                ),
            ],
        },
        {
            "key": "day",
            "heading": "How a business day runs",
            "paragraphs": [
                para(
                    "Each business day follows a fixed order: opening and accruals, any "
                    "dealer default, scheduled flows, then notifications at 10:00 of margin "
                    "calls, collateral checks, overnight rollover, borrowing availability and "
                    "renewal notices."
                ),
                para(
                    "One funding and collateral decision is taken at 10:30. Sale proceeds, "
                    "coupons and draws arrive at 11:00, when secured funding payments fall "
                    "due. Securities deliveries are due by 15:15."
                ),
                para(
                    "At the 16:00 close, sales execute and positions are revalued. Cash "
                    "payments are due by the 18:45 cash deadline: collateral shortfalls, "
                    "variation margin, close-out amounts, collateral interest and fees, in "
                    "that order."
                ),
                para(
                    "An obligation can be met only from resources settled earlier in the day, "
                    "so a sale decided after a margin call settles too late to meet that call. "
                    "Sales "
                    "settle the next business day."
                ),
                para(
                    "At each deadline obligations are paid in full, in order, until the first "
                    "that cannot be. That obligation is the liquidity failure. Nothing is "
                    "paid in part."
                ),
            ],
        },
        {
            "key": "funding",
            "heading": "Funding, margin and collateral terms",
            "paragraphs": [
                para(
                    "The repo lender provides an overnight tranche of {overnight}, rolled at "
                    "the discretion of the lender each morning, and two committed term "
                    "tranches of {term} each, maturing on day {day1} and day {day2}.",
                    overnight=ref.fig("repo.tranches[0].principal", "usd_m"),
                    term=ref.fig("repo.tranches[1].principal", "usd_m"),
                    day1=ref.fig("repo.tranches[1].maturity.day", "days"),
                    day2=ref.fig("repo.tranches[2].maturity.day", "days"),
                ),
                para(
                    "All repo shares one Treasury pool at a {haircut} haircut, tested daily. "
                    "The lender also offers uncommitted borrowing of up to {uncommitted} and "
                    "a committed standby facility of {standby}.",
                    haircut=ref.fig("repo.haircut", "share"),
                    uncommitted=ref.fig("uncommitted.cap_headroom", "usd_m"),
                    standby=ref.fig("standby.limit", "usd_m"),
                ),
                para(
                    "The standby facility ends if net asset value falls below {floor} of "
                    "opening net asset value or any payment to the lender is overdue.",
                    floor=ref.fig("standby.min_nav_fraction", "share"),
                ),
                para(
                    "Variation margin is paid in cash: called the morning after valuation and "
                    "settled at the cash deadline, with a minimum transfer of {mta}. The fund "
                    "also posts an independent amount in Treasuries to each dealer.",
                    mta=ref.fig("agreements[0].variation_margin.minimum_transfer_amount", "usd_m"),
                ),
                para(
                    "Funding stress starts on day {onset} through six terms: overnight "
                    "rollover, repo haircut, uncommitted availability, term renewal, the "
                    "independent amount multiplier and the standby limit. The combinations "
                    "give {points} funding points.",
                    onset=lattice.fig("onset_day", "days"),
                    points=head.fig(f"{LSS}.frontiers.waterfall.points", "count"),
                ),
            ],
            "table": regime_table(context),
        },
        {
            "key": "market",
            "heading": "Market and dealer default assumptions",
            "paragraphs": [
                para(
                    "The market is the Treasury zero curve at eight maturities and an equity "
                    "index. Daily moves are independent from day to day and fat-tailed, "
                    "estimated on {changes} daily changes from April 2018 to December 2025.",
                    changes=params.fig("sample.n_changes", "count"),
                ),
                para(
                    "Three market regimes set the size and correlation of moves: the full "
                    "sample, an equity-stressed window from February 2020 to February 2021, "
                    "and a rate-stressed window from May 2022 to May 2023."
                ),
                para(
                    "Normal-distribution moves on the same draws are the comparison case. The "
                    "overnight rate is held at {overnight}, and rates have no floor.",
                    overnight=params.fig("as_of.overnight.r_on", "rate"),
                ),
                para(
                    "Each dealer can default, with a daily likelihood that rises after equity "
                    "sell-offs. At a default, margin stops and the close-out value is fixed "
                    "{period} later.",
                    period=ref.fig("agreements[0].close_out.margin_period_days", "days"),
                ),
                para(
                    "An amount the dealer owes the fund at close-out is recovered at {rate}, "
                    "with no recovery cash inside the horizon. Terminated hedges are not "
                    "replaced.",
                    rate=ref.fig("agreements[0].close_out.recovery_rate", "share"),
                ),
            ],
        },
        {
            "key": "policies",
            "heading": "Decision policies",
            "paragraphs": [
                para(f"{label.short}: {label.long[0].lower()}{label.long[1:]}")
                for label in POLICY_LABELS.values()
            ]
            + [
                para(
                    "Every policy sees only what is known at 10:30. No policy knows the "
                    "market regime, and funding terms not yet notified are assumed unchanged."
                ),
                para(
                    "The optimising policy counts known coupons and cash released earlier as "
                    "inflows when planning; the other policies do not. Every comparison with "
                    "the optimising policy carries this note."
                ),
            ],
        },
        {
            "key": "measurement",
            "heading": "How results are measured",
            "paragraphs": [
                para(
                    "A failure rate is the share of simulated outcomes over {horizon} "
                    "(trials) in which the fund fails, for one fund, funding regime, market "
                    "regime and policy. No unconditional likelihood of failure is stated.",
                    horizon=ref.fig("time.horizon_days", "days"),
                ),
                para(
                    "Each rate carries an exact interval at the {level} level. With no "
                    "failure, the result is shown as no failure observed with a one-sided "
                    "upper bound at the same level, never as a fund that cannot fail.",
                    level=audit.fig("payload.audit.confidence", "share"),
                ),
                para(
                    "Policies are compared on the same trials, so differences are measured "
                    "trial by trial. Intervals are not jointly valid across comparisons shown "
                    "together; significance adjusted for multiple comparisons is published "
                    "alongside."
                ),
                para(
                    "The reverse stress view shows the least severe failing shock found by "
                    "the search at the search resolution, never a minimum or a guarantee. No "
                    "failure "
                    "found within the searched range never means the fund cannot fail."
                ),
            ],
        },
        {
            "key": "not_computed",
            "heading": "What was not computed",
            "paragraphs": not_computed_paragraphs(context),
        },
        {
            "key": "limitations",
            "heading": "Limitations",
            "paragraphs": [
                para(
                    "The fund, the contracts, funding terms, liquidation costs, swap spread "
                    "and credit terms are synthetic, and funding regimes carry no "
                    "likelihood. Only conditional failure rates for this fund are stated."
                ),
                para(
                    "Daily moves are independent, with no volatility clustering within the "
                    "horizon. Heavy tails are extended through one common factor for rates and "
                    "equities. The overnight rate is constant beside a moving curve."
                ),
                para(
                    "Leverage and cash effects are measured only under tightened and severe "
                    "funding in the rate-stressed market. Cases without failure cannot be "
                    "ranked below the upper bound."
                ),
                para(
                    "Contract-term effects are measured for two policies under two funding "
                    "regimes at the reference fund, except removal of the standby facility, "
                    "also measured at leverage 6.4x and in the full-sample market."
                ),
                para(
                    "The optimising policy is compared on weighted samples of trials in three "
                    "cases, with planning inputs that differ from the other policies as "
                    "disclosed."
                ),
                para(
                    "Failures are rare for the reference fund under normal and tightened "
                    "funding, so dealer default comparisons rest mostly on minimum cash "
                    "headroom. Default depends only weakly on margined exposure by "
                    "construction."
                ),
                para(
                    "Reverse stress results rest on an assumption that was checked and found "
                    "broken in one group of searches; at {count} waterfall funding points no "
                    "economically significant least severe failure is stated.",
                    count=head.fig(
                        f"{LSS}.frontiers.waterfall.failures_found."
                        "numerical_scale_without_economic_statement_full_scan",
                        "count",
                    ),
                ),
            ],
        },
        {
            "key": "corrections",
            "heading": "Corrections after the principal computation",
            "paragraphs": corrections(context),
        },
        {
            "key": "checking",
            "heading": "How the published figures can be checked",
            "paragraphs": [
                para(
                    "Rebuild from the published records: every published result is rebuilt "
                    "from the stored per-trial records alone and compared exactly, figure for "
                    "figure. "
                    "Nothing is simulated again; this checks how each figure is derived."
                ),
                para(
                    "Sample-based check: a sample of {trials} trials, {scenarios} fixed "
                    "scenarios and {searches} reverse stress searches, declared in advance, "
                    "is simulated again and compared with the published records.",
                    trials=_entries(sample, "payload.paths"),
                    scenarios=_entries(sample, "payload.scenarios"),
                    searches=_entries(sample, "payload.searches"),
                ),
                para(
                    "Agreement is exact on the type of computer that produced the records and "
                    "within a stated rounding margin on others."
                ),
                para(
                    "A complete recomputation of every trial and search was not performed. "
                    "The sample-based check is not a substitute for one. Instructions are in "
                    "the public repository."
                ),
                para(
                    "The published set holds {files} files and the principal computation "
                    "covered {runs} simulated 30-day outcomes.",
                    files=publication.fig("payload.files", "count"),
                    runs=sessions.fig("payload.first_run.path_runs", "count"),
                ),
            ],
        },
        {
            "key": "data_sources",
            "heading": "Data sources and notices",
            "paragraphs": [
                para(
                    "Market moves are estimated from public data. The equity figures are "
                    "derived statistics only; the source file is not redistributed. Swap "
                    "spread, funding, credit and liquidation terms are synthetic."
                )
            ],
            "sources": data_sources(context),
        },
    ]
    return {"blocks": blocks}


def _entries(source: Source, path: str) -> dict[str, object]:
    """The number of entries of a list field."""
    return _fig(len(_list(source.get(path), path)), "count", source.file, f"{path} (entries)")


def _leverage(context: SiteContext, configuration: str) -> dict[str, object]:
    """Balance-sheet leverage of a configuration: total assets over NAV at the opening."""
    file = f"config/grid/{configuration}.json"
    grid = Source(context, file)
    treasuries = sum(
        _num(_map(t).get("opening_market_value")) for t in _list(grid.get("treasuries"))
    )
    cash = _num(grid.get("opening_cash"))
    equity = _num(grid.get("equity.opening_market_value"))
    repo = sum(_num(_map(t).get("principal")) for t in _list(grid.get("repo.tranches")))
    assets = cash + treasuries + equity
    return _fig(
        round(assets / (assets - repo), 6),
        "ratio",
        file,
        "(opening_cash + treasuries[].opening_market_value + equity.opening_market_value) "
        "/ (same - repo.tranches[].principal)",
    )


def solvency_counts(context: SiteContext) -> dict[str, object]:
    """Cases with failures in which every failing trial had positive NAV at failure.

    Raises:
        SiteError: If any case with failures had a failing trial at or below zero NAV.
    """
    claims = _list(_at(context.load(SOLVENCY), "payload.claims"))
    with_failures = 0
    for item in claims:
        claim = _map(item)
        if claim.get("status") != "reported":
            continue
        found = _at(claim, "value.positive_nav_share")
        if not isinstance(found, Mapping):
            continue
        share = found
        events = share.get("events")
        if isinstance(events, int) and events > 0:
            with_failures += 1
            if _num(share.get("estimate")) != 1.0:
                raise SiteError("a failing trial had NAV at or below zero")
    return _fig(
        with_failures,
        "count",
        SOLVENCY,
        "payload.claims[].value.positive_nav_share (events > 0, estimate 1)",
    )


def regime_table(context: SiteContext) -> dict[str, object]:
    """The three stochastic funding regimes as a table of figures."""
    regimes = Source(context, "config/regimes.json")
    columns = [
        ("overnight_rollover_onset", "Overnight rollover on day 5", "share"),
        ("repo_haircut", "Repo haircut", "share"),
        ("uncommitted_availability", "Uncommitted borrowing available", "share"),
        ("term_renewal", "Term repo renewed", ""),
        ("ia_multiplier", "Independent amount multiplier", "ratio"),
    ]
    rows: list[dict[str, object]] = []
    for index, item in enumerate(_list(regimes.get("regimes"))):
        regime = _map(item)
        cells: list[object] = []
        for name, _, unit in columns:
            if not unit:
                cells.append("Yes" if regime.get(name) else "No")
            else:
                cells.append(regimes.fig(f"regimes[{index}].{name}", unit))
        rows.append({**labelled(_str(regime.get("name")), FUNDING), "cells": cells})
    return {"columns": [label for _, label, _ in columns], "rows": rows}


def not_computed_paragraphs(context: SiteContext) -> list[dict[str, object]]:
    """The not-computed entries of the claim register, by reason, in plain words."""
    head = Source(context, HEADLINE)
    reasons = _list(head.get("payload.register.not_computed_by_reason"))
    plain = {
        "outside the 22 resilience cells": (
            "{n} figures for fund and regime combinations outside the modelled ones, "
            "such as normal funding at higher leverage. Nothing is estimated or filled."
        ),
        "does not search this configuration": (
            "{n} reverse stress results for funds, policies and phasings searched at the "
            "named funding points only, or not at all."
        ),
        "rolling-horizon policy at the named points": (
            "{n} reverse stress results for the optimising policy without the standby facility."
        ),
        "would need a new counterparty study run": (
            "{n} figures of dealer default losses at other close-out periods and price "
            "moves, which would need a new counterparty computation."
        ),
        "the arm runs on a paired sample": (
            "{n} figures of the optimising policy for a whole case, because that policy ran "
            "on a weighted sample; changes are reported in the comparisons with that policy "
            "instead."
        ),
        "the close-out period changes only": (
            "{n} figures of close-out period sensitivity in a case with no dealer default."
        ),
        "the recovery rate changes only": (
            "{n} figures of recovery rate sensitivity in a case with no dealer default."
        ),
        "withdrawn": (
            "{n} figures of the first-order sizing estimate, withdrawn because no full "
            "computation of the case was made."
        ),
    }
    out = [
        para(
            "Every entry that was not computed is listed with the reason. These "
            "combinations are shown as not computed and are not selectable as results."
        )
    ]
    for index, item in enumerate(reasons):
        entry = _map(item)
        reason = _str(entry.get("reason"))
        if reason.startswith("not_applicable"):
            continue
        matched = [text for marker, text in plain.items() if marker in reason]
        if len(matched) != 1:
            raise SiteError(f"no plain wording for a register reason: {reason[:60]}")
        out.append(
            para(
                matched[0],
                n=head.fig(f"payload.register.not_computed_by_reason[{index}].entries", "count"),
            )
        )
    return out


def corrections(context: SiteContext) -> list[dict[str, object]]:
    """The corrections recorded after the principal computation."""
    head = Source(context, HEADLINE)
    audit = Source(context, AUDIT)
    return [
        para(
            "A bookkeeping error under the one-day grace period gave some trials of one case "
            "an incomplete result. The error was corrected and the four cases of that term were "
            "computed again; earlier records are kept."
        ),
        para(
            "{n} reverse stress searches were repeated with the full scan, with earlier "
            "results kept alongside.",
            n=audit.fig("payload.repetition.searches_repeated", "count"),
        ),
        para(
            "The optimising policy stayed on the declared weighted sample; extending a "
            "comparison to every trial applies to contract terms only."
        ),
        para(
            "Exposure profiles were computed separately, because the stored counterparty "
            "record holds none."
        ),
        para(
            "Labels and counts in the published records were corrected without changing any "
            "estimate."
        ),
        para(
            "Every correction is recorded in the published records; {unconverged} searches "
            "remain unsettled and carry no least severe statement.",
            unconverged=head.fig(f"{LSS}.unconverged", "count"),
        ),
    ]


def _file_format(url: str) -> str:
    """Format of the data file a source address opens, from the file extension or the
    ``filetype`` query; empty when neither names one."""
    parts = urlsplit(url)
    kinds = parse_qs(parts.query).get("filetype", [])
    suffix = parts.path.rsplit("/", 1)[-1].rpartition(".")[2] if "." in parts.path else ""
    return (kinds[0] if kinds else suffix).upper()


def _link(source: Mapping[str, object]) -> dict[str, object]:
    """The provider's page address where the data manifest holds one, and a plain label of
    what the data address opens: a data file to download, never a page."""
    page = source.get("page_url")
    kind = _file_format(_str(source.get("url")))
    return {
        "pageUrl": _str(page) if page else None,
        "pageLabel": "Provider page" if page else None,
        "urlKind": "data_file",
        "urlLabel": f"Source data file ({kind})" if kind else "Source data file",
    }


def data_sources(context: SiteContext) -> list[dict[str, object]]:
    """Data sources with their citations and notices, copied from the data manifest."""
    manifest = _map(_map(context.load(MANIFEST)).get("sources"), MANIFEST)
    uses = {
        "fed_gsw": "Treasury zero rates, 1 to 10 years",
        "fed_h15_bills": "3- and 6-month bill yields",
        "french_daily_factors": "Daily US equity market return",
        "nyfed_sofr": "Overnight rate",
    }
    names = {
        "fed_gsw": "Fitted Treasury zero curve",
        "fed_h15_bills": "H.15 Selected Interest Rates",
        "french_daily_factors": "Kenneth R. French Data Library",
        "nyfed_sofr": "Secured Overnight Financing Rate (SOFR)",
    }
    out: list[dict[str, object]] = []
    for key in sorted(manifest):
        source = _map(manifest[key])
        if key not in uses:
            raise SiteError(f"no plain use for data source {key}")
        out.append(
            {
                "key": key,
                "label": names[key],
                "provider": _str(source.get("provider")),
                "use": uses[key],
                "url": _str(source.get("url")),
                **_link(source),
                "citation": _str(source.get("citation")),
                "notice": _str(source.get("notice")),
                "source": {"file": MANIFEST, "field": f"sources.{key}"},
            }
        )
    return out


# Meta --------------------------------------------------------------------------------------


UNITS: Final[dict[str, Label]] = {
    "usd_m": Label("USD millions", "Amounts in USD millions, two decimals"),
    "share": Label("Percent", "Share stored as a fraction, shown as a percentage"),
    "count": Label("Count", "Whole number with thousands separators, such as 23 of 8,000"),
    "days": Label("Business days", "Business days from the opening, day 1 to day 30"),
    "ratio": Label("Multiple", "Multiple such as 1.4x"),
    "severity": Label("Severity", "Size of a market move against typical moves, two decimals"),
    "rate": Label("Rate", "Rate stored as a fraction, shown in percent or basis points"),
    "pp": Label("Percentage points", "Difference of two percentages"),
}


def meta_dataset(context: SiteContext) -> dict[str, object]:
    """Labels, units, standing statements and the scale of the published work."""
    sessions = Source(context, SESSIONS)
    head = Source(context, HEADLINE)
    publication = Source(context, PUBLICATION)
    audit = Source(context, AUDIT)
    reasons = _list(head.get("payload.register.not_computed_by_reason"))
    by_design = sum(
        _int(_map(r).get("entries"))
        for r in reasons
        if "not computed by design" in _str(_map(r).get("reason"))
        or "withdrawn" in _str(_map(r).get("reason"))
    )
    by_status = "payload.register.by_status"

    def labels(table: Mapping[str, Label]) -> list[dict[str, str]]:
        return [{"key": k, "short": v.short, "long": v.long} for k, v in table.items()]

    reference = Source(context, REFERENCE)
    return {
        "repository": REPOSITORY,
        "horizon": reference.fig("time.horizon_days", "days"),
        "labels": {
            "funds": labels(FUNDS),
            "fundingRegimes": labels(FUNDING),
            "marketRegimes": labels(MARKETS),
            "marketLaws": labels(LAWS),
            "policies": labels(POLICY_LABELS),
            "counterparties": labels(COUNTERPARTIES),
            "obligations": labels(OBLIGATIONS),
            "contractTerms": labels(TERMS),
            "statuses": labels(STATUSES),
            "reverseOutcomes": labels(OUTCOMES),
            "searchMethods": labels(METHODS),
            "phasing": labels(RAMP_LABELS),
            "standby": labels(STANDBY_LABELS),
            "deadlines": labels(POSITIONS),
            "decisions": labels(ACTIONS),
            "fundingCoordinates": labels(FUNDING_COORDINATES),
        },
        "units": [{"key": k, "label": v.short, "format": v.long} for k, v in UNITS.items()],
        "formatting": {
            "share": "Percent to the precision of the source; fractions are never shown raw.",
            "count": "Counts shown as 23 of 8,000.",
            "amount": "USD millions with the unit stated, such as USD 4.53m.",
            "interval": "Intervals in square brackets after the estimate.",
            "noFailure": "Zero events shown as no failure observed with the one-sided bound.",
        },
        "statements": {
            "synthetic": (
                "The fund is synthetic. Every result is modelled under stated assumptions "
                "and describes no actual fund."
            ),
            "modelled": "All figures are modelled results, not market or fund observations.",
            "horizon": "Horizon: 30 business days from 2 January 2026.",
            "currency": "Amounts in USD millions unless stated.",
            "conditioning": (
                "Every figure depends on the fund, funding regime, market regime and "
                "policy; no unconditional likelihood of failure is stated."
            ),
            "failure": (
                "A liquidity failure is a missed contractual payment or delivery, not "
                "insolvency, which is net asset value at or below zero."
            ),
        },
        "scale": {
            "trials": sessions.fig("payload.totals.path_runs", "count"),
            "principalTrials": sessions.fig("payload.first_run.path_runs", "count"),
            "storedTrials": sessions.fig("payload.first_run.runner.path_runs", "count"),
            "searches": audit.fig("payload.searches", "count"),
            "searchesRepeated": audit.fig("payload.repetition.searches_repeated", "count"),
            "registerEntries": _fig(
                sum(_int(v) for v in _map(head.get(by_status)).values()),
                "count",
                HEADLINE,
                by_status,
            ),
            "reported": head.fig(f"{by_status}.reported", "count"),
            "notComputed": head.fig(f"{by_status}.not_computed", "count"),
            "notComputedByDesign": _fig(
                by_design,
                "count",
                HEADLINE,
                "payload.register.not_computed_by_reason[].entries (by design and withdrawn)",
            ),
            "notApplicable": head.fig(f"{by_status}.not_applicable", "count"),
            "unconverged": head.fig(f"{by_status}.unconverged", "count"),
            "publishedFiles": publication.fig("payload.files", "count"),
        },
    }


DATASETS: Final[dict[str, Dataset]] = {
    "reverse": reverse_dataset,
    "methodology": methodology_dataset,
    "meta": meta_dataset,
}

__all__ = ["DATASETS", "Label", "labelled", "searches"]
