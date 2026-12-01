/*
  The map of funding points: a keyboard-operable grid of 192 squares, one per combination of
  the six funding terms. Rows: overnight rollover and repo haircut. Columns: standby facility,
  uncommitted borrowing, term repo renewal and independent amount. A square shows the least
  severe failing shock found by the search at that point, or the outcome when there is none.

  Built locally because the shared HeatGrid draws an SVG without selectable cells and has no
  treatment for a negligible-only failure.
*/
import { useId, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import type { FrontierPoint, ReverseData } from "../../data/reverse";
import { DataTable, policyLabel, sourceAttrs, type PolicyKey } from "../../ui";
import { kindOf, resultAt, termsOf, type MapLayout } from "./model";
import { KIND_LABEL, Mark, MarkKeys, OutOf, shortSeverity, type Ramp } from "./parts";

type Props = {
  data: ReverseData;
  layout: MapLayout;
  policy: PolicyKey;
  ramp: Ramp;
  selected: string | undefined;
  onSelect: (key: string) => void;
};

/* Track widths between columns and rows, wider between larger groups. */
const colGap = (j: number) => (j % 8 === 0 ? 14 : j % 4 === 0 ? 8 : j % 2 === 0 ? 4 : 2);
const rowGap = (i: number) => (i % 3 === 0 ? 10 : 2);

function cellText(data: ReverseData, point: FrontierPoint, policy: PolicyKey): string {
  const r = resultAt(point, policy);
  const kind = kindOf(r?.outcome.key);
  const terms = termsOf(data, point)
    .map((t) => `${t.term}: ${t.level}`)
    .join("; ");
  const named = point.named ? `${point.named.label}. ` : "";
  const result = kind === "severity" && r?.severity ? `${KIND_LABEL.severity}, severity ${shortSeverity(r.severity)}` : KIND_LABEL[kind];
  return `${named}${terms}: ${result}`;
}

export function FrontierMap({ data, layout, policy, ramp, selected, onSelect }: Props) {
  const id = useId();
  const refs = useRef(new Map<string, HTMLDivElement>());
  const [showTable, setShowTable] = useState(false);
  const { rowTiers, colTiers, rows, cols } = layout;
  const summary = data.frontier.summary[policy === "buffer" ? "buffer" : "waterfall"];
  const wf = data.frontier.summary.waterfall;

  /* Grid lines: two row-header tracks, then data columns separated by gap tracks. */
  const colTracks: string[] = ["var(--reverse-rh1)", "var(--reverse-rh2)"];
  const colLine: number[] = [];
  cols.forEach((_, j) => {
    if (j > 0) colTracks.push(`${colGap(j)}px`);
    colTracks.push("var(--reverse-cell)");
    colLine.push(colTracks.length);
  });
  const headRows = colTiers.length + 1;
  const rowTracks: string[] = Array.from({ length: headRows }, () => "auto");
  rowTracks.push("6px");
  const rowLine: number[] = [];
  rows.forEach((_, i) => {
    if (i > 0) rowTracks.push(`${rowGap(i)}px`);
    rowTracks.push("var(--reverse-cell)");
    rowLine.push(rowTracks.length);
  });
  const gridStyle: CSSProperties = { gridTemplateColumns: colTracks.join(" "), gridTemplateRows: rowTracks.join(" ") };

  /* Column header groups per tier: consecutive columns sharing the tier prefix. */
  const colGroups = colTiers.map((t, k) => {
    const groups: { start: number; end: number; label: string }[] = [];
    cols.forEach((c, j) => {
      const prefix = c.slice(0, k + 1).join(".");
      const last = groups[groups.length - 1];
      const lastPrefix = last ? cols[last.start].slice(0, k + 1).join(".") : "";
      if (last && lastPrefix === prefix) last.end = j;
      else groups.push({ start: j, end: j, label: t.levels[c[k]].label });
    });
    return groups;
  });
  const outerRows: { start: number; end: number; label: string }[] = [];
  rows.forEach((r, i) => {
    const last = outerRows[outerRows.length - 1];
    if (last && rows[last.start][0] === r[0]) last.end = i;
    else outerRows.push({ start: i, end: i, label: rowTiers[0].levels[r[0]].label });
  });

  const move = (e: KeyboardEvent, i: number, j: number) => {
    let ni = i;
    let nj = j;
    if (e.key === "ArrowRight") nj = Math.min(cols.length - 1, j + 1);
    else if (e.key === "ArrowLeft") nj = Math.max(0, j - 1);
    else if (e.key === "ArrowDown") ni = Math.min(rows.length - 1, i + 1);
    else if (e.key === "ArrowUp") ni = Math.max(0, i - 1);
    else if (e.key === "Home") nj = 0;
    else if (e.key === "End") nj = cols.length - 1;
    else if (e.key === "PageUp") ni = 0;
    else if (e.key === "PageDown") ni = rows.length - 1;
    else return;
    e.preventDefault();
    const p = layout.at(ni, nj);
    if (!p) return;
    onSelect(p.key);
    refs.current.get(p.key)?.focus();
  };

  const selectedPos = selected ? layout.position.get(selected) : undefined;
  const tabTarget = selected && selectedPos ? selected : layout.at(0, 0)?.key;

  const tableRows = data.frontier.points.map((p) => {
    const row: Record<string, unknown> = { key: p.key, terms: p.named ? `${p.label} (${p.named.label})` : p.label };
    for (const pol of data.frontier.policies) {
      const r = p.results[pol.key];
      const kind = kindOf(r?.outcome.key);
      row[pol.key] = kind === "severity" && r?.severity ? r.severity : KIND_LABEL[kind];
    }
    return row;
  });

  return (
    <figure className="reverse-map" aria-labelledby={`${id}-t`}>
      <h2 id={`${id}-t`} className="mb-h2 reverse-map__title">
        Least severe failing shock found, by funding terms
      </h2>
      <p id={`${id}-r`} className="reverse-map__reading">
        Each square is one of <OutOf figure={summary.points} /> funding points of the reference fund under the {policyLabel(policy)} policy, with
        the shock phased in {data.frontier.ramp.label.toLowerCase()}. Darker squares mean a smaller shock breaks the fund.
      </p>
      <MarkKeys
        ramp={ramp}
        lo={wf.smallest}
        hi={wf.largest}
        kinds={["severity", "flat", "negligible", "unconverged", "none-found", "not-computed"]}
        extra={
          <li className="reverse-keys__item">
            <span className="reverse-mark reverse-mark--named-key" aria-hidden="true" />
            <span>Named funding regime</span>
          </li>
        }
      />
      <p className="reverse-map__how mb-small">Select a square to see the funding terms and the failing shock. Arrow keys move between squares.</p>
      <div className="reverse-map__scroll" role="region" aria-label="Map of funding points, scrollable" tabIndex={0}>
        <div className="reverse-map__grid" style={gridStyle} role="grid" aria-labelledby={`${id}-t`} aria-describedby={`${id}-r`}>
          <div className="reverse-map__heads" aria-hidden="true">
            {colTiers.map((t, k) => (
              <div key={`tier-${t.coord}`} className="reverse-map__tier" style={{ gridRow: k + 1, gridColumn: "1 / 3" }}>
                {t.label}
              </div>
            ))}
            {colGroups.map((groups, k) =>
              groups.map((g) => (
                <div
                  key={`g-${k}-${g.start}`}
                  className={`reverse-map__colhead reverse-map__colhead--t${k}`}
                  style={{ gridRow: k + 1, gridColumn: `${colLine[g.start]} / ${colLine[g.end] + 1}` }}
                >
                  {g.label}
                </div>
              )),
            )}
            <div className="reverse-map__rowtitle" style={{ gridRow: headRows, gridColumn: 1 }}>
              {rowTiers[0].label}
            </div>
            <div className="reverse-map__rowtitle reverse-map__c2" style={{ gridRow: headRows, gridColumn: 2 }}>
              {rowTiers[1].label}
            </div>
            {outerRows.map((g) => (
              <div key={`r-${g.start}`} className="reverse-map__rowhead reverse-map__rowhead--outer" style={{ gridColumn: 1, gridRow: `${rowLine[g.start]} / ${rowLine[g.end] + 1}` }}>
                {g.label}
              </div>
            ))}
            {rows.map((r, i) => (
              <div key={`h-${i}`} className="reverse-map__rowhead reverse-map__c2" style={{ gridColumn: 2, gridRow: rowLine[i] }}>
                {rowTiers[1].levels[r[1]].label}
              </div>
            ))}
          </div>
          {rows.map((_, i) => (
            <div key={`row-${i}`} role="row" className="reverse-map__row">
              {cols.map((__, j) => {
                const p = layout.at(i, j);
                if (!p) {
                  return (
                    <div key={j} role="gridcell" className="reverse-map__cell" style={{ gridRow: rowLine[i], gridColumn: colLine[j] }} aria-label={KIND_LABEL["not-computed"]}>
                      <Mark kind="not-computed" fill className="reverse-map__mark" />
                    </div>
                  );
                }
                const r = resultAt(p, policy);
                const kind = kindOf(r?.outcome.key);
                const fig = kind === "severity" ? r?.severity : kind === "negligible" ? r?.negligibleSeverity : kind === "unconverged" ? r?.severity : undefined;
                const isSel = p.key === selected;
                return (
                  <div
                    key={p.key}
                    ref={(el) => {
                      if (el) refs.current.set(p.key, el);
                      else refs.current.delete(p.key);
                    }}
                    role="gridcell"
                    tabIndex={p.key === tabTarget ? 0 : -1}
                    aria-selected={isSel}
                    aria-label={cellText(data, p, policy)}
                    className={`reverse-map__cell${isSel ? " is-selected" : ""}${p.named ? " is-named" : ""}`}
                    style={{ gridRow: rowLine[i], gridColumn: colLine[j] }}
                    onClick={() => onSelect(p.key)}
                    onKeyDown={(e) => move(e, i, j)}
                    {...(fig ? sourceAttrs(fig) : {})}
                  >
                    <Mark kind={kind} ramp={ramp} figure={kind === "severity" ? fig : undefined} fill className="reverse-map__mark" />
                    {kind === "severity" && fig?.value != null && (
                      <span className={`reverse-map__val${ramp.light(fig.value) ? " is-light" : ""}`} aria-hidden="true">
                        {shortSeverity(fig)}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
      <div className="mb-chart__table">
        <button type="button" className="mb-button mb-press" aria-expanded={showTable} aria-controls={`${id}-d`} onClick={() => setShowTable((v) => !v)}>
          {showTable ? "Hide data table" : "Show data table"}
        </button>
        <div id={`${id}-d`} className="mb-chart__tablebody" hidden={!showTable}>
          <DataTable
            caption="Least severe failing shock found, by funding point"
            hideCaption
            note={`Severity, reference fund, shock phased in ${data.frontier.ramp.label.toLowerCase()}.`}
            rowKey="key"
            columns={[
              { key: "terms", header: "Funding terms" },
              ...data.frontier.policies.map((p) => ({ key: p.key, header: p.label, align: "right" as const })),
            ]}
            rows={tableRows}
          />
        </div>
      </div>
    </figure>
  );
}

