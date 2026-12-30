/*
  The four named funding regimes for every fund and policy: one small grid per policy (rows are
  the phasing of the shock and the standby facility, columns the four regimes), each cell in the
  map's own treatment with its severity or outcome in words. The fund follows the shared
  selection. Combinations that were not searched read "Not computed", in the cells and in the
  note that says why.
*/
import { ArrowDownIcon } from "@phosphor-icons/react";
import { SelectionBar, useSelection } from "../../app/selection";
import type { Labelled, ReverseData, SearchResult } from "../../data/reverse";
import { Num, POLICY_MARKER, fundLabel, markerPath, policyLabel } from "../../ui";
import { FRONTIER_RAMP, FUND_KEY, POLICY_KEY, POLICY_ORDER, SHORT, coordIndex, coverageFor, kindOf } from "./model";
import { OutcomeSwatch } from "./parts";

const STANDBY = ["0.0", "5.0"];

type Row = { key: string; ramp: string; standby: string; computed: boolean; cells: Record<string, SearchResult | undefined> };

function Cell({ result, computed, onFollow }: { result: SearchResult | undefined; computed: boolean; onFollow: (key: string) => void }) {
  const kind = computed ? kindOf(result) : "not_computed";
  const fig = kind === "failure_found" || kind === "unconverged" ? result?.severity : kind === "numerical_only" ? result?.negligibleSeverity : undefined;
  return (
    <div className={`reverse-regime__cell is-${kind}`}>
      <OutcomeSwatch kind={kind} severity={result?.severity} size={14} />
      {kind === "failure_found" && fig ? (
        <span className="reverse-regime__sev">
          <Num figure={fig} />
        </span>
      ) : (
        <span className="reverse-regime__word">{SHORT[kind]}</span>
      )}
      {result?.replay && (
        <button type="button" className="reverse-regime__follow" onClick={() => onFollow(result.replay!.key)}>
          Day by day
          <ArrowDownIcon size={12} weight="bold" aria-hidden />
        </button>
      )}
    </div>
  );
}

export function NamedRegimes({ data, onFollow }: { data: ReverseData; onFollow: (key: string) => void }) {
  const { selection } = useSelection();
  const fundKey = FUND_KEY[selection.fund];
  const standbyIndex = coordIndex(data, "standby_limit");
  const standbyCoord = data.fundingCoordinates[standbyIndex];
  const standbyText = (key: string) => {
    const level = standbyCoord?.levels.find((l) => Number(l.key) === Number(key));
    return Number(key) === 0 ? "No standby facility" : `Standby facility ${(level?.label ?? "").replace(/USD /g, "USD\u00a0")}`;
  };
  const regimes: Labelled[] = data.namedPoints[0]?.points.map((p) => p.point) ?? [];
  const ramps: Labelled[] = [];
  for (const c of data.coverage) if (!ramps.some((r) => r.key === c.ramp.key)) ramps.push(c.ramp);

  const groups = POLICY_ORDER.map((slug) => {
    const policyKey = POLICY_KEY[slug];
    const rows: Row[] = [];
    const reasons = new Set<string>();
    for (const ramp of ramps) {
      const cov = coverageFor(data, fundKey, policyKey, ramp.key);
      if (cov?.reason && cov.status === "computed" && !cov.allFundingPoints) {
        /* The standard "named points only" sentence is said once for the section. */
        if (cov.standby.length < 2) reasons.add(cov.reason);
      }
      for (const sb of STANDBY) {
        const computed = !!cov && cov.status === "computed" && cov.standby.some((s) => Number(s.key) === Number(sb));
        if (cov && cov.status !== "computed" && cov.reason) reasons.add(cov.reason);
        const cells: Record<string, SearchResult | undefined> = {};
        if (computed) {
          const group = data.namedPoints.find(
            (g) => g.fund.key === fundKey && g.policy.key === policyKey && g.ramp.key === ramp.key && Number(g.standby.key) === Number(sb),
          );
          if (group) for (const p of group.points) cells[p.point.key] = p.result;
          else if (ramp.key === FRONTIER_RAMP && fundKey === data.frontier.fund.key) {
            for (const p of data.frontier.points) {
              if (p.named && Number(p.levels[standbyIndex]) === Number(sb)) cells[p.named.key] = p.results[policyKey];
            }
          }
        }
        rows.push({ key: `${ramp.key}-${sb}`, ramp: ramp.label, standby: standbyText(sb), computed, cells });
      }
    }
    const any = rows.some((r) => r.computed);
    return { slug, rows, reasons: [...reasons], any };
  });

  const shared = data.coverage.find((c) => c.status === "computed" && !c.allFundingPoints && c.standby.length === 2)?.reason;

  return (
    <div className="reverse-regimes">
      <div className="reverse-regimes__bar">
        <SelectionBar dims={["fund"]} label="Fund for the named funding regimes" />
        {shared && <p className="reverse-regimes__why">{shared}</p>}
      </div>
      <div className="reverse-regimes__grid" aria-label={`Least severe failing shock found at the named funding regimes, ${fundLabel(selection.fund)}`} role="group">
        {groups.map((g) => (
          <section key={g.slug} className={`reverse-regime${g.any ? "" : " is-none"}`} aria-labelledby={`reverse-regime-${g.slug}`}>
            <h3 id={`reverse-regime-${g.slug}`} className="reverse-regime__title">
              <svg width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true" className="reverse-regime__marker">
                <path className={POLICY_MARKER[g.slug] === "ring" ? "is-ring" : undefined} d={markerPath(POLICY_MARKER[g.slug], 0, 0, 5)} />
              </svg>
              {policyLabel(g.slug)}
            </h3>
            <table className="reverse-regime__table">
              <caption className="mb-visually-hidden">
                {policyLabel(g.slug)} policy, {fundLabel(selection.fund)}
              </caption>
              <thead>
                <tr>
                  <th scope="col" className="mb-visually-hidden">
                    Phasing and standby facility
                  </th>
                  {regimes.map((r) => (
                    <th key={r.key} scope="col">
                      {r.label.replace(" funding", "")}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {g.rows.map((row) => (
                  <tr key={row.key}>
                    <th scope="row">
                      <span>{row.ramp}</span>
                      <span className="reverse-regime__sb">{row.standby}</span>
                    </th>
                    {regimes.map((r) => (
                      <td key={r.key}>
                        <Cell result={row.cells[r.key]} computed={row.computed} onFollow={onFollow} />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            {g.reasons.map((r) => (
              <p key={r} className="reverse-regime__why">
                {/* The cells name this state "Not computed"; the note under them uses the same name. */}
                {r.replace(/^Not searched:/, "Not computed:")}
              </p>
            ))}
          </section>
        ))}
      </div>
    </div>
  );
}
