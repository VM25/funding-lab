/*
  Searches at the four named funding regimes for every fund, policy, phasing and standby limit.
  The fund follows the shared selection. Combinations that were not searched stay "Not computed".
*/
import { SelectionBar, useSelection } from "../../app/selection";
import type { Labelled, ReverseData, SearchResult } from "../../data/reverse";
import { DataTable, Notice, Num, POLICIES, fundLabel, policyLabel } from "../../ui";
import { FRONTIER_RAMP, FUND_KEY, POLICY_KEY, coverageFor, kindOf, type CellKind } from "./model";
import { Mark, MarkKeys, type Ramp } from "./parts";

type Row = {
  key: string;
  label: string;
  cells: Record<string, SearchResult | undefined>;
  computed: boolean;
};

const STANDBY = ["0.0", "5.0"];

/* Short cell words; the key above the table gives each in full. */
const SHORT: Record<CellKind, string> = {
  severity: "",
  flat: "Fails with no shock",
  negligible: "Negligible only",
  unconverged: "Not settled",
  "none-found": "No failure found",
  "not-computed": "Not computed",
};

function Result({ result, ramp, onFollow }: { result: SearchResult | undefined; ramp: Ramp; onFollow: (key: string) => void }) {
  const kind = kindOf(result?.outcome.key);
  const fig = kind === "severity" || kind === "unconverged" ? result?.severity : kind === "negligible" ? result?.negligibleSeverity : undefined;
  return (
    <span className="reverse-named__cell">
      <Mark kind={kind} ramp={ramp} figure={kind === "severity" ? fig : undefined} />
      {kind === "severity" && fig ? (
        <Num figure={fig} />
      ) : kind === "not-computed" ? (
        <span className="reverse-named__nc">Not computed</span>
      ) : (
        <span className="reverse-named__word">{SHORT[kind]}</span>
      )}
      {result?.replay && (
        <button type="button" className="reverse-named__follow" onClick={() => onFollow(result.replay!.key)}>
          Day by day
        </button>
      )}
    </span>
  );
}

export function NamedPoints({ data, ramp, onFollow }: { data: ReverseData; ramp: Ramp; onFollow: (key: string) => void }) {
  const { selection } = useSelection();
  const fundKey = FUND_KEY[selection.fund];
  const standbyCoord = data.fundingCoordinates.find((c) => c.key === "standby_limit");
  const standbyIndex = data.fundingCoordinates.findIndex((c) => c.key === "standby_limit");
  const standbyText = (key: string) => {
    const level = standbyCoord?.levels.find((l) => l.key === key);
    return Number(key) === 0 ? "no standby facility" : `standby facility ${level?.label ?? ""}`;
  };

  /* Named regime columns, in the published order. */
  const columns: Labelled[] = data.namedPoints[0]?.points.map((p) => p.point) ?? [];
  const ramps: Labelled[] = [];
  for (const c of data.coverage) if (!ramps.some((r) => r.key === c.ramp.key)) ramps.push(c.ramp);

  const rows: Row[] = [];
  const reasons = new Set<string>();
  for (const pol of POLICIES) {
    const policyKey = POLICY_KEY[pol.value];
    for (const ramp of ramps) {
      const cov = coverageFor(data, fundKey, policyKey, ramp.key);
      const base = `${policyLabel(pol.value)}, ${ramp.label.toLowerCase()}`;
      if (!cov || cov.status === "not_computed") {
        if (cov?.reason) reasons.add(cov.reason);
        rows.push({ key: `${pol.value}-${ramp.key}`, label: base, cells: {}, computed: false });
        continue;
      }
      if (cov.reason) reasons.add(cov.reason);
      for (const sb of STANDBY) {
        const key = `${pol.value}-${ramp.key}-${sb}`;
        const label = `${base}, ${standbyText(sb)}`;
        if (!cov.standby.some((s) => Number(s.key) === Number(sb))) {
          rows.push({ key, label, cells: {}, computed: false });
          continue;
        }
        const cells: Record<string, SearchResult | undefined> = {};
        const group = data.namedPoints.find(
          (g) => g.fund.key === fundKey && g.policy.key === policyKey && g.ramp.key === ramp.key && Number(g.standby.key) === Number(sb),
        );
        if (group) {
          for (const p of group.points) cells[p.point.key] = p.result;
        } else if (ramp.key === FRONTIER_RAMP && fundKey === data.frontier.fund.key) {
          for (const p of data.frontier.points) {
            if (p.named && Number(p.levels[standbyIndex]) === Number(sb)) cells[p.named.key] = p.results[policyKey];
          }
        }
        rows.push({ key, label, cells, computed: true });
      }
    }
  }

  return (
    <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-5)" }}>
      <SelectionBar dims={["fund"]} label="Fund for the named funding regimes" />
      <MarkKeys kinds={["flat", "negligible", "unconverged", "none-found", "not-computed"]} />
      <DataTable
        caption={`Least severe failing shock found at the named funding regimes, ${fundLabel(selection.fund)}, severity`}
        rowKey="key"
        columns={[
          { key: "label", header: "Policy, phasing and standby facility" },
          ...columns.map((c) => ({
            key: c.key,
            header: c.label,
            render: (r: Row) => <Result result={r.computed ? r.cells[c.key] : undefined} ramp={ramp} onFollow={onFollow} />,
          })),
        ]}
        rows={rows}
        note="Severity of the least severe failing shock found by the search; larger is more extreme. Results are for a synthetic fund over the stated horizon."
      />
      {[...reasons].map((r) => (
        <Notice key={r}>{r}</Notice>
      ))}
    </div>
  );
}
