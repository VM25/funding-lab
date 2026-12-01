"""Dataset to record parity.

Walks every figure object ({value, unit, status, source: {file, field}}) in every dataset under
frontend/public/data, resolves source.file and source.field in the repository and compares the
exported value (and lower, upper, events, trials where the record holds them) with the record.

Read-only on the repository. Run:
    .venv/bin/python frontend/tests/parity/dataset_to_record.py   (from the repository root)

Writes a JSON summary to stdout's last line and a detailed report next to this file only when
PARITY_OUT is set (path of the report file).
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "frontend" / "public" / "data"
sys.path.insert(0, str(ROOT / "src"))

REL = 1e-9
ABS = 1e-12

_cache: dict[str, Any] = {}


def load(file: str) -> Any:
    if file not in _cache:
        _cache[file] = json.loads((ROOT / file).read_text())
    return _cache[file]


# Path resolution --------------------------------------------------------------------------

TOKEN = re.compile(r"\.?([A-Za-z_$][A-Za-z0-9_$]*)|\[(\d+|\*|)\]")


class UnresolvableError(Exception):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


def resolve(obj: Any, path: str) -> Any:
    """JSON path with list indices; [] or [*] maps over a list and returns a list."""
    pos = 0
    tokens = []
    for m in TOKEN.finditer(path):
        if m.start() != pos:
            raise UnresolvableError("syntax", path)
        pos = m.end()
        tokens.append(m)
    if pos != len(path):
        raise UnresolvableError("syntax", path)

    def go(o: Any, i: int) -> Any:
        if i == len(tokens):
            return o
        m = tokens[i]
        if m.group(1) is not None:
            if not isinstance(o, dict) or m.group(1) not in o:
                raise UnresolvableError("missing key", f"{path} at {m.group(1)}")
            return go(o[m.group(1)], i + 1)
        idx = m.group(2)
        if not isinstance(o, list):
            raise UnresolvableError("missing key", f"{path}: not a list")
        if idx in ("", "*"):
            return [go(x, i + 1) for x in o]
        k = int(idx)
        if k >= len(o):
            raise UnresolvableError("missing key", f"{path}: index {k} out of range")
        return go(o[k], i + 1)

    return go(obj, 0)


def as_number(x: Any) -> float | None:
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return float(x) if not (isinstance(x, float) and math.isnan(x)) else None
    if isinstance(x, dict) and set(x) == {"$float"}:
        return None
    if isinstance(x, list):
        vals = [as_number(v) for v in x]
        if any(v is None for v in vals):
            return None
        return math.fsum(vals)  # type: ignore[arg-type]
    return None


def close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= max(ABS, REL * max(abs(a), abs(b)))


# Opening report --------------------------------------------------------------------------

_opening: dict[str, Any] = {}


def opening(file: str) -> Any:
    if file not in _opening:
        from marginbound.config.opening import opening_report
        from marginbound.config.schema import load_fund_config

        _opening[file] = opening_report(load_fund_config(ROOT / file)).model_dump(mode="json")
    return _opening[file]


# Expression evaluation -------------------------------------------------------------------

REF = re.compile(
    r"(?:(?P<file>[A-Za-z0-9_\-/]+\.json):|(?P<opening>opening:))?"
    r"(?P<path>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|\[\d*\*?\])*)"
)


def evaluate(expr: str, file: str) -> float | None:
    """Evaluate a field that combines references with + - x / and parentheses."""
    text = expr
    if " / (same - " in text:
        num = text.split(" / ")[0]
        text = text.replace("(same - ", "(" + num.strip("()") + " - ")
    text = text.replace(
        " / NAV",
        " / (opening_cash + treasuries[].opening_market_value"
        " + equity.opening_market_value - repo.tranches[].principal)",
    )
    text = text.replace(" over ", " / ").replace(" x ", " * ")
    out = []
    pos = 0
    for m in REF.finditer(text):
        if m.start() < pos:
            continue
        out.append(text[pos : m.start()])
        path = m.group("path")
        if m.group("file") is None and m.group("opening") is None and re.fullmatch(r"\d+", path):
            out.append(path)
        else:
            if m.group("opening"):
                v = resolve(opening(file), path)
            elif m.group("file"):
                v = resolve(load(m.group("file")), path)
            else:
                v = resolve(load(file), path)
            n = as_number(v)
            if n is None:
                return None
            out.append(repr(n))
        pos = m.end()
    out.append(text[pos:])
    code = "".join(out)
    if not re.fullmatch(r"[0-9eE.+\-*/() ]+", code):
        raise UnresolvableError("expression", expr)
    return float(eval(code))


# Figures ---------------------------------------------------------------------------------


def walk(o: Any, path: list, fn: str, out: list, parents: list) -> None:
    if isinstance(o, dict):
        if isinstance(o.get("source"), dict) and "value" in o and "unit" in o:
            out.append((fn, path, o, list(parents)))
        for k, v in o.items():
            walk(v, [*path, k], fn, out, [*parents, o])
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, [*path, i], fn, out, [*parents, o])


def jpath(p: list) -> str:
    return "".join(f"[{x}]" if isinstance(x, int) else f".{x}" for x in p).lstrip(".")


VALUE_KEYS = ("estimate", "value", "mean", "rate")
LOWER_KEYS = ("lower", "mean_lower")
UPPER_KEYS = ("upper", "mean_upper")
TRIALS_KEYS = ("trials", "n_paths", "n_pairs")

CLAIM_STATUS = {
    "reported": {"computed", "no_failure_observed"},
    "not_computed": {"not_computed"},
    "not_applicable": {"not_applicable"},
    "unconverged": {"unconverged"},
}


def compare(fig: dict, target: Any) -> list[str]:
    """Differences between an exported figure and its record target."""
    diffs = []
    if isinstance(target, dict) and set(target) != {"$float"}:
        val = next((target[k] for k in VALUE_KEYS if k in target), None)
        nums = [as_number(v) for v in target.values()]
        if (
            not any(k in target for k in VALUE_KEYS)
            and target
            and all(isinstance(v, (int, float)) for v in target.values())
        ):
            total = math.fsum(nums)  # type: ignore[arg-type]
            if close(fig["value"], total):
                return []
            if fig.get("trials") is not None and close(fig["trials"], total):
                return (
                    []
                    if close(fig["value"], 0.0)
                    else [f"value {fig['value']} vs record parts {target}"]
                )
            return [f"value {fig['value']} vs record parts {target} (sum {total})"]
        if val is None and not any(k in target for k in VALUE_KEYS):
            if (
                fig["status"] in ("not_computed", "not_applicable", "unconverged")
                and fig["value"] is None
            ):
                return []
            raise UnresolvableError(
                "record object without a single value", ",".join(sorted(target))[:80]
            )
        if not close(fig["value"], as_number(val)):
            diffs.append(f"value {fig['value']!r} vs record {val!r}")
        for keys, name in ((LOWER_KEYS, "lower"), (UPPER_KEYS, "upper")):
            rec = next((target[k] for k in keys if k in target), None)
            if name in fig and rec is not None and not close(fig[name], as_number(rec)):
                diffs.append(f"{name} {fig[name]!r} vs record {rec!r}")
        if (
            "events" in fig
            and "events" in target
            and not close(fig["events"], as_number(target["events"]))
        ):
            diffs.append(f"events {fig['events']!r} vs record {target['events']!r}")
        rec_trials = next((target[k] for k in TRIALS_KEYS if k in target), None)
        if (
            "trials" in fig
            and rec_trials is not None
            and not close(fig["trials"], as_number(rec_trials))
        ):
            diffs.append(f"trials {fig['trials']!r} vs record {rec_trials!r}")
        return diffs
    if isinstance(target, str):
        if fig["value"] is not None:
            diffs.append(f"value {fig['value']!r} vs record string {target!r}")
        return diffs
    n = as_number(target)
    if n is None and isinstance(target, list):
        if fig["status"] == "not_computed" and fig["value"] is None:
            raise UnresolvableError("not-computed figure citing a whole list of claims", "")
        if fig["unit"] == "count" and close(fig["value"], float(len(target))):
            return []
        raise UnresolvableError("record list", "")
    if not close(fig["value"], n):
        diffs.append(f"value {fig['value']!r} vs record {target!r}")
    if n is None and fig["status"] == "computed":
        diffs.append(f"status computed but record holds no number ({target!r})")
    return diffs


def check_claim_status(fig: dict) -> list[str]:
    m = re.match(r"payload\.claims\[(\d+)\]", fig["source"]["field"])
    if not m or "claim_register" not in fig["source"]["file"]:
        return []
    claim = load(fig["source"]["file"])["payload"]["claims"][int(m.group(1))]
    allowed = CLAIM_STATUS.get(claim["status"], set())
    # a reported claim can still hold a not-applicable sub-figure (NaN) or an unconverged one
    if claim["status"] == "reported":
        allowed = allowed | {"not_applicable", "unconverged"}
        # a quantity the reported claim does not hold is shown as not computed, without a value
        if fig["status"] == "not_computed" and fig["value"] is None:
            allowed = allowed | {"not_computed"}
    if fig["status"] not in allowed:
        return [f"status {fig['status']} vs claim status {claim['status']}"]
    return []


# Special sources -------------------------------------------------------------------------

_library = None


def library():
    global _library
    if _library is None:
        from marginbound.calibration.parameters import (
            NODE_COMPONENTS,
            REFERENCE_NODE_COMPONENT,
            read_parameters,
        )
        from marginbound.stress.scenarios import node_moves, scenario_library

        params = read_parameters(ROOT / "data/calibration/parameters.json")
        node = NODE_COMPONENTS.index(REFERENCE_NODE_COMPONENT)
        by_name = {d.name: d for d in scenario_library(params)}
        _library = (params, node, by_name, node_moves)
    return _library


def scenario_value(field: str) -> float:
    m = re.match(r"scenario library (\S+): (.*)$", field)
    if not m:
        raise UnresolvableError("scenario library syntax", field)
    params, node, by_name, node_moves = library()
    d = by_name.get(m.group(1))
    if d is None:
        raise UnresolvableError("scenario not in library", m.group(1))
    what = m.group(2)
    if what.startswith("equity move"):
        return math.expm1(d.shock.moves[3])
    if what.startswith("5-year zero-rate move"):
        return float(node_moves(params, d.shock)[node])
    if what == "severity":
        return float(d.severity)
    if what == "ramp_days":
        return float(d.shock.ramp_days)
    if what == "onset_day":
        return float(d.shock.onset_day)
    raise UnresolvableError("scenario library quantity", what)


def loadings_move(file: str, block: str, node_years: float) -> float:
    params = load("data/calibration/parameters.json")
    idx = params["node_maturities_years"].index(node_years)
    row = params["factors"]["loadings"][idx]
    moves = resolve(load(file), f"payload.{block}.moves")
    f = (moves["rate_factor_1"], moves["rate_factor_2"], moves["rate_factor_3"])
    return math.fsum(a * b for a, b in zip(row, f, strict=True))


_counts: dict | None = None


def scenario_counts():
    global _counts
    if _counts is None:
        named = {}
        for p in load("config/lattice.json")["named_points"]:
            key = (
                f"lattice:rho={float(p['overnight_rollover'])!r}:h={float(p['repo_haircut'])!r}"
                f":k={float(p['uncommitted_availability'])!r}:renew={int(bool(p['term_renewal']))}"
                f":m={float(p['ia_multiplier'])!r}"
            )
            named[key] = p["name"]
        c: dict = collections.defaultdict(lambda: [0, 0])
        for claim in load("data/study/claim_register/scenario_outcome.json")["payload"]["claims"]:
            v = claim["value"]
            if claim["status"] != "reported" or not isinstance(v, dict) or "context" not in v:
                continue
            ctx = v["context"]
            k = (
                ctx["configuration"],
                named[ctx["funding"]],
                float(ctx["standby_limit"]),
                ctx["policy"],
            )
            c[k][1] += 1
            c[k][0] += int(bool(v["outcome"]["failed"]))
        _counts = c
    return _counts


# Replay checks ---------------------------------------------------------------------------


def replay_checks(datasets: dict) -> tuple[dict, list]:
    """Checks of replayed figures against the published outcome each replay names.
    Returns {id(figure): 'equal'|'different'|'intermediate'} and a list of differences."""
    verdict: dict[int, str] = {}
    diffs: list = []

    def mark(fig, ok, what, where):
        if fig is None:
            return
        verdict[id(fig)] = "equal" if ok else "different"
        if not ok:
            diffs.append({"where": where, "check": what, "value": fig.get("value")})

    fund = datasets.get("funding.json", {})
    for i, t in enumerate(fund.get("timelines", [])):
        where = f"funding.json timelines[{i}] ({t['funding']['key']}, {t['policy']['key']})"
        rec = resolve(load(t["record"]["file"]), t["record"]["field"])
        led = t.get("ledger")
        if not led:
            continue
        days = led["days"]
        heads = [(d["headroom"] or d["free_cash"])["value"] for d in days]
        ok = close(min(heads), as_number(rec["min_headroom"]))
        if not ok:
            diffs.append(
                {
                    "where": where,
                    "check": "min ledger headroom equals published min_headroom",
                    "value": min(heads),
                    "record": rec["min_headroom"],
                }
            )
        if rec["failed"]:
            last = days[-1]
            mark(
                last["headroom"],
                close(last["headroom"]["value"], -as_number(rec["unmet_amount"])),
                "failure-day headroom equals minus published unmet amount",
                where,
            )
            ok_day = last["day"] == rec["failure_day"]
            if not ok_day:
                diffs.append(
                    {
                        "where": where,
                        "check": "last ledger day equals failure day",
                        "value": last["day"],
                        "record": rec["failure_day"],
                    }
                )
            raf = t.get("resources_at_failure") or {}
            if raf:
                mark(
                    raf.get("nav"),
                    close(raf["nav"]["value"], as_number(rec["nav_at_failure"])),
                    "NAV at failure equals published",
                    where,
                )
                gap = raf["amount_due"]["value"] - raf["free_cash"]["value"]
                ok2 = close(gap, as_number(rec["unmet_amount"]))
                mark(
                    raf.get("amount_due"),
                    ok2,
                    "amount due less free cash equals published unmet",
                    where,
                )
                mark(
                    raf.get("free_cash"),
                    ok2 and close(raf["free_cash"]["value"], last["free_cash"]["value"]),
                    "free cash at failure equals failure-day free cash",
                    where,
                )
                failed_entries = [
                    e
                    for o in led["obligations"]
                    for e in o["entries"]
                    if (e.get("status") or {}).get("key") == "failed"
                ]
                if len(failed_entries) == 1:
                    mark(
                        failed_entries[0]["amount"],
                        close(failed_entries[0]["amount"]["value"], raf["amount_due"]["value"]),
                        "failed obligation amount equals amount due at failure",
                        where,
                    )
        else:
            ok_day = days[-1]["day"] == t["outcome"].get("horizon", 30) or days[-1]["day"] == 30
            if not ok_day:
                diffs.append(
                    {
                        "where": where,
                        "check": "ledger runs to day 30 without failure",
                        "value": days[-1]["day"],
                    }
                )
            tfc = as_number(rec.get("terminal_free_cash"))
            mark(
                days[-1]["free_cash"],
                close(days[-1]["free_cash"]["value"], tfc),
                "day-30 free cash equals published terminal free cash",
                where,
            )
        for d in days:
            if close((d["headroom"] or d["free_cash"])["value"], as_number(rec["min_headroom"])):
                verdict.setdefault(
                    id(d["headroom"] or d["free_cash"]), "equal" if ok else "different"
                )

    rev = datasets.get("reverse.json", {})
    for i, r in enumerate(rev.get("replays", [])):
        where = f"reverse.json replays[{i}] ({r.get('key')})"
        f = r.get("failure")
        days = r.get("days") or []
        if not f or not days:
            continue
        last = days[-1]
        mark(
            last["day"],
            last["day"]["value"] == f["day"]["value"],
            "last replay day equals published failure day",
            where,
        )
        gap = f["amount"]["value"] - f["freeCash"]["value"]
        mark(
            f["freeCash"],
            close(gap, f["unmet"]["value"]) or abs(gap - f["unmet"]["value"]) < 1e-9,
            "amount less free cash equals published unmet amount",
            where,
        )
        # NAV on the failure day equals the published NAV at failure
        # (only when the failure falls at the cash deadline, after the close revaluation; a
        # failure in the morning securities window is valued before the close the row shows)
        src = f["nav"]["source"]
        position = resolve(load(src["file"]), src["field"].replace(".nav_at_failure", ".position"))
        if position == "cash_deadline":
            mark(
                last["nav"],
                close(last["nav"]["value"], f["nav"]["value"]),
                "failure-day NAV equals published NAV at failure",
                where,
            )
        # failing obligation on the last day carries the published amount
        unmet = [o for o in last.get("obligations", []) if o.get("met") is False]
        if unmet:
            mark(
                unmet[0]["amount"],
                close(unmet[0]["amount"]["value"], f["amount"]["value"]),
                "missed obligation amount equals published amount",
                where,
            )
        if r.get("severity"):
            pass
        # equity change on the last day versus the published equity move is not comparable
        # (ramp); rates: the last-day rate change is not published.
    return verdict, diffs


# Aggregates described in words -----------------------------------------------------------


def aggregate(fig: dict, field: str, file: str, path: list, parents: list) -> float:
    """Recompute an aggregate figure whose field describes a count, sum or extreme."""
    leaf = path[-1]
    if " rates times the notional" in field:
        m = re.match(r"agreements\[(\d+)\]", field)
        rep = opening(file)
        return as_number(rep["independent_amounts"][int(m.group(1))]["requirement"])  # type: ignore[index]
    if "solvency_at_failure" in file:
        claims = [c for c in load(file)["payload"]["claims"] if c["status"] == "reported"]
        with_fail = [
            c for c in claims if (c["value"].get("positive_nav_share") or {}).get("events", 0) > 0
        ]
        if leaf in ("cells_with_failures", "cases"):
            return float(len(with_fail))
        if leaf == "cells_all_failures_solvent":
            return float(
                sum(1 for c in with_fail if c["value"]["positive_nav_share"]["estimate"] == 1.0)
            )
        ratios = [
            c["value"]["ratio_median"]["value"]
            for c in with_fail
            if isinstance(c["value"].get("ratio_median"), dict)
        ]
        if leaf == "nav_ratio_median_highest":
            return max(ratios)
        if leaf == "nav_ratio_median_lowest":
            return min(ratios)
    if "not_computed_by_reason[].entries (by design and withdrawn)" in field:
        reasons = load(file)["payload"]["register"]["not_computed_by_reason"]
        return float(
            sum(
                r["entries"]
                for r in reasons
                if r["reason"].startswith("not_computed: not computed by design")
                or "withdrawn" in r["reason"]
            )
        )
    if field.endswith("(entries)"):
        return float(len(resolve(load(file), field.split(" ")[0])))
    if field.startswith("payload.outcome == no_failure_found"):
        n = t = 0
        for f in (ROOT / file).glob("*.json"):
            d = json.loads(f.read_text())["payload"]
            if d.get("superseded_by") is not None or d.get("outcome") != "no_failure_found":
                continue
            t += 1
            n += (d.get("method") or {}).get("used") == "probe_bisect"
        if fig.get("trials") != t:
            raise ValueError(f"trials {fig.get('trials')} vs {t}")
        return float(n)
    if field.startswith("payload.repetition.searches[]."):
        key = parents[-1]["key"]
        sub = field.split("[].")[1].split(".")[0]
        return float(
            sum(
                1
                for s in load(file)["payload"]["repetition"]["searches"]
                if s[sub]["comparison"] == key
            )
        )
    if re.fullmatch(r"[A-Za-z0-9_.]+\[\][A-Za-z0-9_.]*", field):
        return as_number(resolve(load(file), field))  # type: ignore[return-value]
    raise UnresolvableError("aggregate described in words", field[:100])


# Main ------------------------------------------------------------------------------------


def main() -> None:
    datasets = {p.name: json.loads(p.read_text()) for p in sorted(DATA.glob("*.json"))}
    figs: list = []
    for name, d in datasets.items():
        walk(d, [], name, figs, [])

    replay_verdict, replay_diffs = replay_checks(datasets)
    counts = collections.Counter()
    unresolved = collections.Counter()
    unresolved_examples: dict[str, str] = {}
    different: list = []
    kinds = collections.Counter()

    for fn, path, fig, parents in figs:
        src = fig["source"]
        field, file = src["field"], src["file"]
        loc = f"{fn}:{jpath(path)}"
        try:
            if not (ROOT / file).exists():
                raise UnresolvableError("file missing", file)
            if field == "replay" or field.endswith(" replay"):
                kinds["replay"] += 1
                v = replay_verdict.get(id(fig))
                if v is None:
                    raise UnresolvableError(
                        "replay intermediate (no published field to compare)", ""
                    )
                if v == "different":
                    raise ValueError("replay check failed")
                diffs = []
            elif field.startswith("scenario library "):
                kinds["scenario library"] += 1
                diffs = compare(fig, scenario_value(field))
            elif "counted where value.context" in field:
                kinds["counted"] += 1
                parent = parents[-2] if len(parents) >= 2 else {}
                pol_idx = path[-1]
                policies = [p["key"] for p in datasets["stress-scenarios.json"]["policies"]]
                k = (
                    parent["fund"]["key"],
                    parent["funding"]["key"],
                    float(parent["standby"]["key"]),
                    policies[pol_idx],
                )
                ev, tr = scenario_counts().get(k, [None, None])
                diffs = []
                if not close(fig["value"], ev):
                    diffs.append(f"value {fig['value']} vs counted {ev}")
                if fig.get("trials") != tr:
                    diffs.append(f"trials {fig.get('trials')} vs counted {tr}")
            elif field.endswith("moves x loadings"):
                kinds["moves x loadings"] += 1
                key = path[-1]
                years = {"rate3m": 0.25, "rate5y": 5.0, "rate10y": 10.0}.get(key)
                if years is None:
                    raise UnresolvableError("moves x loadings without a node name", key)
                block = field.split(".")[1]
                diffs = compare(fig, loadings_move(file, block, years))
            elif re.search(r" x | \+ | over | / |^\(", field) and "rates times" not in field:
                kinds["expression"] += 1
                diffs = compare(fig, evaluate(field, file))
            elif field.startswith("opening:"):
                kinds["opening"] += 1
                diffs = compare(fig, resolve(opening(file), field[len("opening:") :]))
            elif re.search(r"\[\*?\]|\(| == | rates times |, counted", field):
                kinds["aggregate described in words"] += 1
                try:
                    diffs = compare(fig, aggregate(fig, field, file, path, parents))
                except ValueError as e:
                    diffs = [str(e)]
            else:
                kinds["path"] += 1
                diffs = compare(fig, resolve(load(file), field))
                diffs += check_claim_status(fig)
        except UnresolvableError as e:
            unresolved[e.kind] += 1
            unresolved_examples.setdefault(
                e.kind, f"{loc} <- {file} :: {field[:120]} ({e.detail[:80]})"
            )
            continue
        except ValueError:
            different.append(
                {
                    "where": loc,
                    "file": file,
                    "field": field,
                    "exported": fig["value"],
                    "recorded": "replay check failed",
                }
            )
            counts["different"] += 1
            continue
        if diffs:
            counts["different"] += 1
            different.append(
                {
                    "where": loc,
                    "file": file,
                    "field": field,
                    "exported": fig.get("value"),
                    "differences": diffs,
                }
            )
        else:
            counts["equal"] += 1

    report = {
        "figures": len(figs),
        "by_kind": dict(kinds),
        "resolved_equal": counts["equal"],
        "resolved_different": counts["different"],
        "not_resolvable": sum(unresolved.values()),
        "not_resolvable_by_kind": dict(unresolved),
        "not_resolvable_examples": unresolved_examples,
        "different": different,
        "replay_structure_differences": replay_diffs,
    }
    out = os.environ.get("PARITY_OUT")
    if out:
        Path(out).write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("different",)}
            | {"different_first": different[:40]},
            indent=1,
        )
    )
    sys.exit(1 if counts["different"] or replay_diffs else 0)


if __name__ == "__main__":
    main()
