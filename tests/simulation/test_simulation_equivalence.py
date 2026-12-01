"""Bit-identical regression of complete path records and of the rolling-horizon decisions.

A fixed sample of path runs is computed and each run is reduced to one SHA-256 digest of
its canonical plain-data form: the complete path record (``PathRecord.as_record``: status,
failure, every daily record, every obligation and action record, the event log where it is
kept, the reconciliation counters), every ledger entry of the institution it advanced, and,
where they exist, the close-out records of the defaults and, for the rolling-horizon policy,
every decision: the solution of every day-0 coverage variant (status, every stage value and
every variable value), the day-0 decision before rounding, the rounded decision, the
validation of every action proposed and the planned shortfall. Wall-clock times and solver
iteration counts are left out. Floats are written with their shortest round-trip form, so
equal digests mean equal bits.

The digests are compared with those stored in ``tests/fixtures/equivalence_digests.json``.
The sample covers the plain and the reference settings; the four rule policies and the
rolling-horizon policy; the normal, tightened and severe funding regimes and the complete
withdrawal of overnight funding; generated Student-t paths (full-sample and
equity-stressed covariance) and Gaussian paths of the production stream; the flat path and
deterministic shock paths (a jump, a reversal and a five-day ramp); dealer defaults, alone,
together and with a default-contingent equity move; and the sensitivities of a one-day
grace period, same-cutoff netting, restricted use of received margin and net-asset-value
decline termination.

Equal bits are a property of one platform: the stored digests were generated on
``REFERENCE_PLATFORM`` and floating-point library results differ in the last bit between
processor architectures, so on any other platform the digest comparison is skipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "funding"))

import dataclasses
import hashlib
import json
import math
import platform
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Final, Literal

import pytest
from funding_testing import (
    conditions,
    config_with,
    flat,
    open_funding,
    plain_config,
    plain_parameters,
    reference_config,
    reference_parameters,
    shifted,
)

from marginbound.calibration.parameters import ParameterFile
from marginbound.config.schema import FundConfig
from marginbound.counterparty.types import DealerDefault, DefaultSchedule
from marginbound.market.paths import configured_market_model, market_states, simulate
from marginbound.market.state import MarketState
from marginbound.market.streams import PRODUCTION, PathBlock
from marginbound.policies import lexicographic
from marginbound.policies.checker import (
    CheckReport,
    bound_violation,
    check_point,
    constraint_violation,
)
from marginbound.policies.optimised import RollingHorizonPolicy
from marginbound.policies.plantypes import LinearProgram
from marginbound.simulation import (
    PathRecord,
    PathStatus,
    RunOptions,
    run_standard,
    run_with_defaults,
    standard_policy,
)
from marginbound.simulation.plain import PlainValue, to_plain

DIGESTS: Final = Path(__file__).resolve().parents[1] / "fixtures" / "equivalence_digests.json"
REFERENCE_PLATFORM: Final = ("Darwin", "arm64")
on_reference_platform = pytest.mark.skipif(
    (platform.system(), platform.machine()) != REFERENCE_PLATFORM,
    reason="stored digests are bit-exact only on the platform that generated them",
)
"""Stored digests of the sample."""
SCHEMA_VERSION: Final = 1

SETTINGS: Final = ("reference", "plain")
REGIMES: Final = ("normal", "tightened", "severe", "complete_withdrawal")
RULES: Final = ("no_sales", "waterfall", "buffer", "borrowed_buffer")
ROLLING: Final = "rolling_horizon"
STUDENT_ROWS: Final = ((0, "full"), (1, "full"), (2, "full"), (3, "full"), (4, "full"))
STRESSED_ROWS: Final = ((5, "equity_stressed"), (6, "equity_stressed"))
GAUSSIAN_ROWS: Final = ((0, "full"), (1, "full"), (2, "equity_stressed"))
SHOCKS: Final = ("flat", "jump", "reversal", "ramp")
SENSITIVITIES: Final = ("grace", "netting", "restricted", "nav_decline")
SCHEDULES: Final[Mapping[str, DefaultSchedule]] = {
    "a8": DefaultSchedule((DealerDefault("dealer_a", 8),)),
    "b12": DefaultSchedule((DealerDefault("dealer_b", 12),)),
    "both": DefaultSchedule((DealerDefault("dealer_a", 5), DealerDefault("dealer_b", 15))),
}


@dataclass(frozen=True)
class Case:
    """One path run of the sample.

    Attributes:
        key: Unique identifier of the run.
        setting: ``plain`` or ``reference``.
        regime: Funding regime or named lattice point.
        policy: Standard policy name.
        path: Path name: ``t<row>-<covariance>``, ``g<row>-<covariance>`` or a shock name.
        sensitivity: Contract sensitivity, or empty for the setting's own terms.
        schedule: Name of the default schedule, or empty for none.
        move: Default-contingent equity move.
    """

    key: str
    setting: str
    regime: str
    policy: str
    path: str
    sensitivity: str = ""
    schedule: str = ""
    move: float = 0.0
    group: str = field(default="", compare=False)


def _key(*parts: object) -> str:
    return "/".join(str(part) for part in parts if part != "")


def _generated_names() -> tuple[str, ...]:
    student = tuple(f"t{row}-{cov}" for row, cov in (*STUDENT_ROWS, *STRESSED_ROWS))
    gaussian = tuple(f"g{row}-{cov}" for row, cov in GAUSSIAN_ROWS)
    return (*student, *gaussian)


def cases() -> tuple[Case, ...]:
    """Every run of the sample, in a fixed order."""
    found: list[Case] = []
    paths = (*_generated_names(), *SHOCKS)
    for setting in SETTINGS:
        for regime in REGIMES:
            group = f"{setting}/{regime}"
            for policy in RULES:
                for path in paths:
                    found.append(
                        Case(
                            _key(setting, regime, policy, path),
                            setting,
                            regime,
                            policy,
                            path,
                            group=group,
                        )
                    )
            for path in ("t0-full", "g0-full") if regime != "normal" else ("t0-full", "flat"):
                found.append(
                    Case(
                        _key(setting, regime, ROLLING, path),
                        setting,
                        regime,
                        ROLLING,
                        path,
                        group=group,
                    )
                )
    for setting in SETTINGS:
        group = f"{setting}/defaults"
        for regime in ("normal", "severe"):
            for policy in RULES:
                for path, schedule, move in (
                    ("t0-full", "a8", 0.0),
                    ("t1-full", "b12", 0.0),
                    ("jump", "both", -0.05 if regime == "severe" else 0.0),
                ):
                    found.append(
                        Case(
                            _key(setting, regime, policy, path, schedule, move or ""),
                            setting,
                            regime,
                            policy,
                            path,
                            schedule=schedule,
                            move=move,
                            group=group,
                        )
                    )
        found.append(
            Case(
                _key(setting, "normal", ROLLING, "t0-full", "a8"),
                setting,
                "normal",
                ROLLING,
                "t0-full",
                schedule="a8",
                group=group,
            )
        )
    group = "reference/sensitivities"
    for sensitivity in SENSITIVITIES:
        for regime in ("normal", "severe"):
            for policy in RULES:
                for path in ("t2-full", "t5-equity_stressed", "reversal"):
                    found.append(
                        Case(
                            _key("reference", regime, policy, path, sensitivity),
                            "reference",
                            regime,
                            policy,
                            path,
                            sensitivity=sensitivity,
                            group=group,
                        )
                    )
        found.append(
            Case(
                _key("reference", "severe", ROLLING, "reversal", sensitivity),
                "reference",
                "severe",
                ROLLING,
                "reversal",
                sensitivity=sensitivity,
                group=group,
            )
        )
    return tuple(found)


# Settings and paths ----------------------------------------------------------------------


def _sensitivity_updates(config: FundConfig, sensitivity: str) -> dict[str, object]:
    dealers = range(len(config.agreements))
    if sensitivity == "grace":
        return {f"agreements.{i}.termination.grace_period_days": 1 for i in dealers}
    if sensitivity == "netting":
        return {"margin_settlement.same_cutoff_netting": True}
    if sensitivity == "restricted":
        return {f"agreements.{i}.variation_margin.received_cash_use": "restricted" for i in dealers}
    if sensitivity == "nav_decline":
        updates: dict[str, object] = {}
        for i in dealers:
            updates[f"agreements.{i}.termination.nav_decline_enabled"] = True
            updates[f"agreements.{i}.termination.nav_decline_fraction"] = 0.97
        return updates
    raise ValueError(f"unknown sensitivity {sensitivity!r}")


@cache
def configuration(setting: str, sensitivity: str = "") -> FundConfig:
    """Configuration of a setting with a sensitivity applied."""
    base = plain_config() if setting == "plain" else reference_config()
    if not sensitivity:
        return base
    return config_with(base, _sensitivity_updates(base, sensitivity))


def parameters(setting: str) -> ParameterFile:
    """Parameter file of a setting."""
    return plain_parameters() if setting == "plain" else reference_parameters()


@cache
def _generated(setting: str, name: str) -> tuple[MarketState, ...]:
    law: Literal["gaussian", "student_t"] = "gaussian" if name.startswith("g") else "student_t"
    row_text, covariance = name[1:].split("-", 1)
    model = configured_market_model(configuration(setting), parameters(setting), covariance, law)
    paths = simulate(model, PathBlock(PRODUCTION, int(row_text), 1))
    return market_states(model, paths, 0)


def _ramp(
    path: Sequence[MarketState], onset: int, days: int, equity: float, rate: float
) -> tuple[MarketState, ...]:
    nodes = len(path[0].node_rates)
    moved = tuple(path)
    for k in range(days):
        moved = shifted(
            moved,
            onset + k,
            equity_factor=equity ** (1.0 / days),
            node_shift=(rate / days,) * nodes,
        )
    return moved


@cache
def _shock(setting: str, name: str) -> tuple[MarketState, ...]:
    opened = open_funding(configuration(setting), parameters(setting))
    base = flat(opened)
    nodes = len(base[0].node_rates)
    if name == "flat":
        return base
    if name == "jump":
        return shifted(base, 5, equity_factor=1.18, node_shift=(-0.01,) * nodes)
    if name == "reversal":
        moved = shifted(base, 4, equity_factor=0.9, node_shift=(0.02,) * nodes)
        return shifted(moved, 12, equity_factor=1.15, node_shift=(-0.03,) * nodes)
    if name == "ramp":
        return _ramp(base, 5, 5, 0.8, 0.015)
    raise ValueError(f"unknown path {name!r}")


def market_path(setting: str, name: str) -> tuple[MarketState, ...]:
    """Market path of a setting by name."""
    if name in SHOCKS:
        return _shock(setting, name)
    return _generated(setting, name)


# Digests ---------------------------------------------------------------------------------


def _canonical(value: PlainValue) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=True).encode()


def _decisions(policy: RollingHorizonPolicy) -> list[PlainValue]:
    found: list[PlainValue] = []
    for decision in policy.decisions:
        variants: list[PlainValue] = [
            {
                "cure": to_plain(list(variant.cure)),
                "modes": to_plain(dict(variant.modes)),
                "solution": variant.solution.as_record(),
                "values": dict(variant.solution.values),
            }
            for variant in decision.variants
        ]
        found.append(
            {
                "day": decision.day,
                "variants": variants,
                "chosen": decision.chosen,
                "decision": decision.decision.as_record(),
                "rounded": decision.rounded.as_record(),
                "validation": decision.validation.as_record(),
                "planned_shortfall": dict(decision.planned_shortfall),
            }
        )
    return found


def run_case(case: Case, *, stop_at_failure: bool = False) -> dict[str, PlainValue]:
    """Canonical plain-data form of one run."""
    return _run(case, stop_at_failure)[1]


def _run(case: Case, stop_at_failure: bool) -> tuple[PathRecord, dict[str, PlainValue]]:
    config = configuration(case.setting, case.sensitivity)
    chosen_parameters = parameters(case.setting)
    opened = open_funding(config, chosen_parameters)
    funding = conditions(case.regime, config)
    policy = standard_policy(case.policy, config, parameters=chosen_parameters)
    path = market_path(case.setting, case.path)
    options = RunOptions(event_log=case.path in SHOCKS, stop_at_failure=stop_at_failure)
    result: dict[str, PlainValue] = {}
    if case.schedule:
        run = run_with_defaults(
            opened,
            path,
            funding,
            policy,
            SCHEDULES[case.schedule],
            default_move=case.move,
            options=options,
        )
        record = run.record
        result["close_outs"] = to_plain(list(run.close_outs))
        result["settlements"] = to_plain(dict(run.settlements))
        result["not_determined"] = list(run.not_determined)
    else:
        record = run_standard(opened, path, funding, policy, options)
    result["record"] = record.as_record()
    ledger: list[PlainValue] = []
    for entry in opened.state.ledger.export_entries():
        row: dict[str, PlainValue] = dict(entry)
        ledger.append(row)
    result["ledger"] = ledger
    if isinstance(policy, RollingHorizonPolicy):
        result["decisions"] = _decisions(policy)
    return record, result


def digest(case: Case) -> str:
    """SHA-256 digest of the canonical form of one run."""
    return hashlib.sha256(_canonical(run_case(case))).hexdigest()


def compute_digests(selected: Sequence[Case] | None = None) -> dict[str, str]:
    """Digest of every run, by key."""
    return {case.key: digest(case) for case in (cases() if selected is None else selected)}


def write_digests(path: Path = DIGESTS) -> None:
    """Store the digests of the whole sample."""
    stored = {
        "schema_version": SCHEMA_VERSION,
        "runs": len(cases()),
        "digests": compute_digests(),
    }
    path.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")


@cache
def stored() -> Mapping[str, str]:
    """The stored digests by key."""
    data = json.loads(DIGESTS.read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    digests: dict[str, str] = data["digests"]
    assert data["runs"] == len(digests)
    return digests


def _groups() -> Iterator[str]:
    seen: list[str] = []
    for case in cases():
        if case.group not in seen:
            seen.append(case.group)
            yield case.group


# Tests -----------------------------------------------------------------------------------


def test_sample_covers_the_declared_runs() -> None:
    """At least 600 runs with unique keys, every one stored; every setting, regime, policy,
    path kind, schedule and sensitivity present."""
    sample = cases()
    keys = [case.key for case in sample]
    assert len(keys) >= 600
    assert len(set(keys)) == len(keys)
    assert set(keys) == set(stored())
    assert {c.setting for c in sample} == set(SETTINGS)
    assert {c.regime for c in sample} == set(REGIMES)
    assert {c.policy for c in sample} == {*RULES, ROLLING}
    assert {c.path[0] for c in sample if c.path not in SHOCKS} == {"t", "g"}
    assert {c.path for c in sample} >= set(SHOCKS)
    assert {c.schedule for c in sample} == {"", *SCHEDULES}
    assert {c.sensitivity for c in sample} == {"", *SENSITIVITIES}
    assert any(c.move != 0.0 for c in sample)
    assert sum(c.policy == ROLLING for c in sample) >= 16


@on_reference_platform
@pytest.mark.parametrize("group", list(_groups()))
def test_records_are_bit_identical(group: str) -> None:
    """Every run of a group reproduces its stored digest exactly."""
    selected = [case for case in cases() if case.group == group]
    expected = stored()
    found = compute_digests(selected)
    differing = sorted(key for key, value in found.items() if expected[key] != value)
    assert not differing, differing


def test_digest_detects_a_changed_bit() -> None:
    """The canonical form distinguishes floats one unit in the last place apart."""
    a = _canonical({"x": 0.1 + 0.2})
    b = _canonical({"x": 0.3})
    assert a != b
    assert hashlib.sha256(a).hexdigest() != hashlib.sha256(b).hexdigest()


def test_stop_at_failure_keeps_the_failure_and_the_records_up_to_it() -> None:
    """With ``stop_at_failure`` the status, survival, failure record, obligations, actions,
    events and the daily records up to the day the failure is determined equal those of the
    full run; the run ends that day. A surviving path is unchanged in every field."""
    selected = [
        case
        for case in cases()
        if case.policy != ROLLING
        and (
            case.group in ("reference/severe", "plain/complete_withdrawal")
            or (case.sensitivity == "grace" and case.regime == "severe")
            or (case.schedule and case.regime == "severe" and case.setting == "reference")
        )
    ]
    failures = 0
    for case in selected:
        full, _ = _run(case, False)
        stopped, _ = _run(case, True)
        assert stopped.status == full.status, case.key
        if full.failure is None:
            assert stopped.as_record() == full.as_record(), case.key
            continue
        failures += 1
        assert stopped.status is PathStatus.LIQUIDITY_FAILURE
        assert stopped.failure is not None
        assert stopped.failure.as_record() == full.failure.as_record(), case.key
        assert (stopped.survival_days, stopped.censored) == (full.survival_days, full.censored)
        last = stopped.failure.grace_expiry_day or stopped.failure.day
        assert [d.day for d in stopped.daily] == list(range(1, last + 1)), case.key
        assert [d.as_record() for d in stopped.daily] == [
            d.as_record() for d in full.daily[:last]
        ], case.key
        assert [o.as_record() for o in stopped.obligations] == [
            o.as_record() for o in full.obligations
        ], case.key
        assert [a.as_record() for a in stopped.actions] == [a.as_record() for a in full.actions], (
            case.key
        )
        if full.events is not None:
            assert stopped.events is not None
            kept = [e.as_record() for e in stopped.events]
            assert kept == [e.as_record() for e in full.events[: len(kept)]], case.key
            assert all(e.day > last for e in full.events[len(kept) :]), case.key
        assert stopped.reconciliation_violations == full.reconciliation_violations == 0
    assert failures >= 40


def _definition(program: LinearProgram, values: Sequence[float]) -> list[str]:
    """Every residual of the check by its definition, constraint by constraint and bound by
    bound, as exact float representations."""
    x = tuple(float(v) for v in values)
    found = [repr(constraint_violation(c, x)) for c in program.constraints]
    found.extend(repr(bound_violation(v, x[k])) for k, v in enumerate(program.variables))
    return found


def test_check_point_equals_its_definition(monkeypatch: pytest.MonkeyPatch) -> None:
    """The independent check of every stage point of generated decisions, and of the same
    points perturbed (shifted, with negative zeros, a NaN and an infinity), gives the
    residual of the per-constraint and per-bound definition exactly, in order."""
    captured: list[tuple[LinearProgram, tuple[float, ...]]] = []

    def keep(program: LinearProgram, values: Sequence[float]) -> CheckReport:
        captured.append((program, tuple(values)))
        return check_point(program, values)

    monkeypatch.setattr(lexicographic, "check_point", keep)
    for setting, regime, path in (("reference", "severe", "t0-full"), ("plain", "normal", "jump")):
        case = Case("probe", setting, regime, ROLLING, path)
        run_case(case)
    monkeypatch.undo()
    assert len(captured) >= 200
    checked = 0
    for program, values in captured[::5]:
        points = [
            values,
            tuple(v + 1e-3 * (k % 7 - 3) for k, v in enumerate(values)),
            tuple(-0.0 if v == 0.0 else v for v in values),
            tuple(math.nan if k == 0 else v for k, v in enumerate(values)),
            tuple(math.inf if k == len(values) - 1 else v for k, v in enumerate(values)),
        ]
        for point in points:
            report = check_point(program, point)
            assert list(report.residuals) == [
                *(c.name for c in program.constraints),
                *(v.name for v in program.variables),
            ]
            assert [repr(r) for r in report.residuals.values()] == _definition(program, point)
            checked += 1
    assert checked >= 200


def test_curves_keep_the_sign_of_zero_rates() -> None:
    """Curves are shared between equal market states; a negative zero rate is never served
    from a curve built with a positive one, or the reverse."""
    base = market_path("plain", "flat")[1]
    rates = tuple(0.0 for _ in base.node_rates)
    negative = tuple(-0.0 for _ in base.node_rates)
    first = dataclasses.replace(base, node_rates=rates).treasury_curve()
    second = dataclasses.replace(base, node_rates=negative).treasury_curve()
    assert [math.copysign(1.0, z) for z in first.zero_rates] == [1.0] * len(rates)
    assert [math.copysign(1.0, z) for z in second.zero_rates] == [-1.0] * len(rates)
    again = dataclasses.replace(base, node_rates=rates).treasury_curve()
    assert again == first and again.zero_rates == first.zero_rates
