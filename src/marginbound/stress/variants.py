"""Contract-term variants: one term at a time away from the reference contract.

Each variant changes exactly one term of a fund configuration and leaves every other term
as it is:

==============================  ==========================================================
Term and levels                 Fields changed
==============================  ==========================================================
renewal notice 0, 1 (2)         ``repo.term_renewal_notice_days``: business days between
                                the binding term-renewal notice and the maturity
received margin restricted      ``variation_margin.received_cash_use`` of every agreement:
(usable)                        variation-margin cash received is held as restricted cash
same-cutoff netting on (off)    ``margin_settlement.same_cutoff_netting``: cash received
                                at the cash deadline may fund payments due at it
independent-amount custody      ``independent_amount.custody`` of every agreement: the
held by the dealer (segregated) dealer holds the collateral, which joins the unsecured
                                claim on its default
grace period 1 (0)              ``termination.grace_period_days`` of every agreement
unwind of pledged collateral    ``repo.dvp_unwind_allowed``: pledged securities cannot be
not allowed (allowed)           sold for settlement against the repo
repo tenor all overnight, all   ``repo.tranches``: the whole opening repo principal in the
term (ladder)                   uncommitted overnight tranche; or split equally across the
                                committed term tranches, as the grid splits added repo
NAV-decline termination on      ``termination.nav_decline_enabled`` of every agreement
(off)
==============================  ==========================================================

The standby facility limit (0, 5, 10) is also a term of the design. A study cell carries it
as its own field and it reaches the engine through the funding conditions;
``standby_variant`` gives the configuration with the limit changed, so that the opening
feasibility of every level is checked like that of every other term.

``variant_report`` builds a variant and opens it: a variant that cannot be built or does
not open feasibly is reported with the reason, never adjusted. Amounts are USD millions.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.opening import Status, opening_report
from marginbound.config.schema import Commitment, Custody, FundConfig, ReceivedCashUse
from marginbound.institution.opening import OpeningInfeasibleError, open_institution
from marginbound.stress.cells import (
    STANDBY_REFERENCE,
    STANDBY_TERM_LEVELS,
    TERM_LEVELS,
    ContractTerm,
    TermVariant,
    term_variants,
)

TERM_FIELDS: Final[dict[ContractTerm, tuple[str, ...]]] = {
    ContractTerm.RENEWAL_NOTICE: ("repo.term_renewal_notice_days",),
    ContractTerm.RECEIVED_MARGIN_USE: ("agreements.*.variation_margin.received_cash_use",),
    ContractTerm.SAME_CUTOFF_NETTING: ("margin_settlement.same_cutoff_netting",),
    ContractTerm.INDEPENDENT_AMOUNT_CUSTODY: ("agreements.*.independent_amount.custody",),
    ContractTerm.GRACE_PERIOD: ("agreements.*.termination.grace_period_days",),
    ContractTerm.PLEDGED_UNWIND: ("repo.dvp_unwind_allowed",),
    ContractTerm.REPO_TENOR: ("repo.tranches",),
    ContractTerm.NAV_DECLINE_TERMINATION: ("agreements.*.termination.nav_decline_enabled",),
}
"""Field paths each term may change; ``*`` stands for every agreement and a path covers
every field below it."""
STANDBY_FIELDS: Final = ("standby.limit",)
"""Field path the standby-limit level changes."""

_CUSTODY: Final = {
    "segregated": Custody.SEGREGATED_CUSTODIAN,
    "held_by_dealer": Custody.HELD_BY_DEALER,
}
_MARGIN_USE: Final = {"usable": ReceivedCashUse.USABLE, "restricted": ReceivedCashUse.RESTRICTED}
_SWITCH: Final = {"off": False, "on": True}
_UNWIND: Final = {"allowed": True, "not_allowed": False}
LADDER: Final = "ladder"
ALL_OVERNIGHT: Final = "all_overnight"
ALL_TERM: Final = "all_term"


class VariantError(ValueError):
    """Raised when a contract-term variant cannot be built for a configuration."""


def _dump(config: FundConfig) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(json.dumps(config.model_dump(mode="json")))
    return data


def _validated(data: Mapping[str, Any], label: str) -> FundConfig:
    try:
        return FundConfig.model_validate(data)
    except ValueError as exc:
        raise VariantError(f"{label}: the configuration is not valid: {exc}") from exc


def _set_agreements(data: dict[str, Any], section: str, name: str, value: object) -> None:
    for agreement in data["agreements"]:
        agreement[section][name] = value


def _tenor(data: dict[str, Any], level: str) -> None:
    tranches: list[dict[str, Any]] = data["repo"]["tranches"]
    if any(float(t["opening_accrued_interest"]) != 0.0 for t in tranches):
        raise VariantError(
            "repo tenor: tranches with interest accrued at the as-of date are not re-split"
        )
    total = math.fsum(float(t["principal"]) for t in tranches)
    overnight = [t for t in tranches if t["commitment"] == Commitment.UNCOMMITTED.value]
    term = [t for t in tranches if t["commitment"] == Commitment.COMMITTED.value]
    if level == ALL_OVERNIGHT:
        if not overnight:
            raise VariantError(
                "repo tenor all overnight: the configuration has no overnight tranche"
            )
        kept = dict(overnight[0])
        kept["principal"] = total
        data["repo"]["tranches"] = [kept]
        return
    if not term:
        raise VariantError("repo tenor all term: the configuration has no term tranche")
    share = total / len(term)
    split = []
    for tranche in term:
        changed = dict(tranche)
        changed["principal"] = share
        split.append(changed)
    data["repo"]["tranches"] = split


def apply_term(config: FundConfig, variant: TermVariant) -> FundConfig:
    """The configuration with one contract term at the variant's level; the configuration
    itself for the reference terms.

    The levels are those of ``TERM_LEVELS``. A configuration whose term is already at the
    variant's level is returned unchanged in that term.

    Raises:
        VariantError: If the variant cannot be built for the configuration.
    """
    if not isinstance(variant, TermVariant):
        raise VariantError(f"expected a TermVariant, got {variant!r}")
    if variant.term is None:
        return config
    term, level = ContractTerm(variant.term), variant.level
    data = _dump(config)
    match term:
        case ContractTerm.RENEWAL_NOTICE:
            data["repo"]["term_renewal_notice_days"] = int(level)
        case ContractTerm.RECEIVED_MARGIN_USE:
            _set_agreements(data, "variation_margin", "received_cash_use", _MARGIN_USE[level].value)
        case ContractTerm.SAME_CUTOFF_NETTING:
            data["margin_settlement"]["same_cutoff_netting"] = _SWITCH[level]
        case ContractTerm.INDEPENDENT_AMOUNT_CUSTODY:
            _set_agreements(data, "independent_amount", "custody", _CUSTODY[level].value)
        case ContractTerm.GRACE_PERIOD:
            _set_agreements(data, "termination", "grace_period_days", int(level))
        case ContractTerm.PLEDGED_UNWIND:
            data["repo"]["dvp_unwind_allowed"] = _UNWIND[level]
        case ContractTerm.REPO_TENOR:
            _tenor(data, level)
        case ContractTerm.NAV_DECLINE_TERMINATION:
            _set_agreements(data, "termination", "nav_decline_enabled", _SWITCH[level])
    return _validated(data, variant.key)


def standby_variant(config: FundConfig, limit: float) -> FundConfig:
    """The configuration with the standby facility limit at ``limit``, USD millions.

    Raises:
        VariantError: If the limit is not finite and non-negative.
    """
    value = float(limit)
    if not (math.isfinite(value) and value >= 0.0):
        raise VariantError(f"the standby limit is finite and non-negative, got {limit!r}")
    data = _dump(config)
    data["standby"]["limit"] = value
    return _validated(data, f"standby:{value!r}")


def changed_fields(first: FundConfig, second: FundConfig) -> tuple[str, ...]:
    """Dotted paths of the leaf fields in which two configurations differ; list positions
    are path components. A list of different length is reported as the list itself."""

    def walk(a: object, b: object, path: str, out: list[str]) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for name in sorted(set(a) | set(b)):
                walk(a.get(name), b.get(name), f"{path}.{name}" if path else name, out)
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for index, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, f"{path}.{index}", out)
        elif a != b:
            out.append(path)

    out: list[str] = []
    walk(_dump(first), _dump(second), "", out)
    return tuple(out)


def _covered(path: str, pattern: str) -> bool:
    parts, wanted = path.split("."), pattern.split(".")
    if len(parts) < len(wanted):
        return False
    return all(w == "*" or w == p for w, p in zip(wanted, parts, strict=False))


def within_term(paths: Sequence[str], patterns: Sequence[str]) -> bool:
    """True when every changed path lies under one of the term's field patterns."""
    return all(any(_covered(path, pattern) for pattern in patterns) for path in paths)


@dataclass(frozen=True, slots=True)
class VariantReport:
    """Whether a contract-term variant of a configuration is built and opens feasibly.

    Attributes:
        configuration: Configuration name.
        key: ``reference``, ``<term>:<level>`` or ``standby_limit:<limit>``.
        changed: Dotted paths of the fields changed from the configuration.
        within_term: Whether every changed field belongs to the varied term.
        feasible: Whether the variant was built and opened feasibly.
        reason: Why the variant is not feasible; empty when it is.
        variant: The built configuration; None when it could not be built.
    """

    configuration: str
    key: str
    changed: tuple[str, ...]
    within_term: bool
    feasible: bool
    reason: str
    variant: FundConfig | None

    def as_record(self) -> dict[str, object]:
        """Plain-data form, without the configuration."""
        return {
            "configuration": self.configuration,
            "key": self.key,
            "changed": list(self.changed),
            "within_term": self.within_term,
            "feasible": self.feasible,
            "reason": self.reason,
        }


def _open(config: FundConfig, parameters: ParameterFile) -> str:
    report = opening_report(config)
    if not report.feasible:
        failing = [c.name for c in report.checks if c.status is not Status.PASS]
        failing += [d.item for d in report.date_checks if d.status is not Status.PASS]
        return f"opening checks fail: {', '.join(failing) or 'unstated'}"
    try:
        open_institution(config, parameters)
    except OpeningInfeasibleError as exc:
        return f"the institution does not open: {', '.join(exc.failures)}"
    except ValueError as exc:
        return f"the institution does not open: {exc}"
    return ""


def _report(
    base: FundConfig,
    key: str,
    patterns: Sequence[str],
    build: Callable[[], FundConfig],
    parameters: ParameterFile,
) -> VariantReport:
    try:
        built = build()
    except VariantError as exc:
        return VariantReport(base.name, key, (), False, False, str(exc), None)
    changed = changed_fields(base, built)
    reason = _open(built, parameters)
    inside = within_term(changed, patterns)
    if not inside:
        reason = reason or f"fields outside the term changed: {', '.join(changed)}"
    return VariantReport(base.name, key, changed, inside, inside and not reason, reason, built)


def variant_report(
    config: FundConfig, parameters: ParameterFile, variant: TermVariant
) -> VariantReport:
    """Build a contract-term variant and open it at the parameter file's as-of state."""
    patterns: tuple[str, ...] = () if variant.term is None else TERM_FIELDS[variant.term]
    return _report(config, variant.key, patterns, lambda: apply_term(config, variant), parameters)


def standby_report(config: FundConfig, parameters: ParameterFile, limit: float) -> VariantReport:
    """Build the configuration at a standby limit and open it."""
    return _report(
        config,
        f"standby_limit:{float(limit)!r}",
        STANDBY_FIELDS,
        lambda: standby_variant(config, limit),
        parameters,
    )


def contract_term_reports(
    config: FundConfig, parameters: ParameterFile
) -> tuple[VariantReport, ...]:
    """Reports of the reference terms, every non-reference level of every term, and every
    non-reference standby limit of the design, in that order."""
    reports = [variant_report(config, parameters, TermVariant())]
    reports += [variant_report(config, parameters, v) for v in term_variants()]
    reports += [standby_report(config, parameters, limit) for limit in STANDBY_TERM_LEVELS]
    return tuple(reports)


def reference_level(term: ContractTerm) -> str:
    """Reference level of a term."""
    return TERM_LEVELS[term][0]


__all__ = [
    "ALL_OVERNIGHT",
    "ALL_TERM",
    "LADDER",
    "STANDBY_FIELDS",
    "STANDBY_REFERENCE",
    "TERM_FIELDS",
    "VariantError",
    "VariantReport",
    "apply_term",
    "changed_fields",
    "contract_term_reports",
    "reference_level",
    "standby_report",
    "standby_variant",
    "variant_report",
    "within_term",
]
