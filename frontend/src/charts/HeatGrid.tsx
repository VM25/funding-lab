/*
  HeatGrid: a lattice of funding points (rows by columns). Each cell is one of:
    "severity"      least severe failing shock found by the search; darker vermilion = smaller shock
    "flat"          fails with no market shock (vermilion with a cross pattern)
    "none-found"    no failure found within the searched range (pale, empty)
    "not-computed"  dashed outline, no fill, never shown as a result
    "unconverged"   search did not settle: faint hatch, no value
  A key under the title names every treatment in words, so no cell relies on colour alone.

  <HeatGrid title="Least severe failing shock found, waterfall" reading="..."
    rows={[{ key: "r1", label: "Rollover 1, haircut 5%" }]}
    cols={[{ key: "c1", label: "Standby 5" }]}
    cells={[{ row: "r1", col: "c1", kind: "severity", figure }]}
    rowTitle="Overnight rollover and haircut" colTitle="Availability, renewal, margin, standby" />

  Props
    rows, cols   { key, label }[]
    cells        { row, col, kind, figure? }[]   figure required for "severity" (unit "severity")
    rowTitle, colTitle   axis titles
    domain       [min, max] severity for the colour scale (default: extent of the severity figures)
    showValues   print values in cells wide enough (default true)
*/
import { extent } from "d3-array";
import type { Figure } from "../data/core";
import { DataTable } from "../ui/DataTable";
import { sourceAttrs } from "../ui/Num";
import { formatSeverity } from "../ui/format";
import { ChartFrame } from "./ChartFrame";

export type CellKind = "severity" | "flat" | "none-found" | "not-computed" | "unconverged";
export type HeatCell = { row: string; col: string; kind: CellKind; figure?: Figure };
type Axis = { key: string; label: string };

type Props = {
  title: string;
  reading: string;
  rows: Axis[];
  cols: Axis[];
  cells: HeatCell[];
  rowTitle: string;
  colTitle: string;
  domain?: [number, number];
  showValues?: boolean;
};

export const KIND_TEXT: Record<CellKind, string> = {
  severity: "Least severe failing shock found",
  flat: "Fails with no market shock",
  "none-found": "No failure found within the searched range",
  "not-computed": "Not computed",
  unconverged: "Search did not settle",
};

/**
 * A step of the severity ramp, from the tokens: 0 is --severity-dark, 1 is --severity-light,
 * mixed in sRGB as the earlier linear scale did. Use it as a style value (CSS variables are not
 * read in SVG presentation attributes).
 */
function severityFill(t: number): string {
  const p = Math.round(Math.min(1, Math.max(0, t)) * 1000) / 10;
  return `color-mix(in srgb, var(--severity-dark), var(--severity-light) ${p}%)`;
}

function Key({ lo, hi }: { lo?: number; hi?: number }) {
  return (
    <span className="mb-keys">
      {lo !== undefined && hi !== undefined && (
        <span className="mb-key">
          <svg width={64} height={14} aria-hidden="true" focusable="false">
            {[0, 1, 2, 3].map((i) => (
              <rect key={i} x={i * 16} width={16} height={14} style={{ fill: severityFill(i / 3) }} />
            ))}
          </svg>
          {`Shock severity ${formatSeverity(lo)} to ${formatSeverity(hi)}, darker is a smaller shock`}
        </span>
      )}
      <span className="mb-key">
        <svg width={14} height={14} aria-hidden="true" focusable="false">
          <rect width={14} height={14} fill="url(#mb-fail-flat)" />
        </svg>
        {KIND_TEXT.flat}
      </span>
      <span className="mb-key">
        <svg width={14} height={14} aria-hidden="true" focusable="false">
          <rect x={0.5} y={0.5} width={13} height={13} className="mb-hg__nonefound" />
        </svg>
        {KIND_TEXT["none-found"]}
      </span>
      <span className="mb-key">
        <svg width={14} height={14} aria-hidden="true" focusable="false">
          <rect x={1} y={1} width={12} height={12} className="mb-hg__nc" />
        </svg>
        {KIND_TEXT["not-computed"]}
      </span>
      <span className="mb-key">
        <svg width={14} height={14} aria-hidden="true" focusable="false">
          <rect width={14} height={14} fill="url(#mb-hatch-none)" stroke="var(--state-none)" />
        </svg>
        {KIND_TEXT.unconverged}
      </span>
    </span>
  );
}

export function HeatGrid({ title, reading, rows, cols, cells, rowTitle, colTitle, domain, showValues = true }: Props) {
  const sev = cells.filter((c) => c.kind === "severity" && c.figure?.value != null).map((c) => c.figure!.value as number);
  const [lo, hi] = domain ?? (extent(sev) as [number | undefined, number | undefined]);
  const color = (v: number) => {
    const a = lo ?? 0;
    const b = hi ?? 1;
    return severityFill(b === a ? 0.5 : (v - a) / (b - a));
  };
  const byKey = new Map(cells.map((c) => [`${c.row}|${c.col}`, c]));
  const minCell = 24;
  const maxCell = 56;
  const longest = Math.max(0, ...cols.map((c) => c.label.length));
  const rotate = longest * 6.2 > maxCell - 6;
  const longestRow = Math.max(0, ...rows.map((r) => r.label.length));
  const left = Math.min(220, Math.max(96, longestRow * 6.6 + 18));
  const top = 34 + (rotate ? Math.ceil(longest * 6.2 * 0.77) : 16);

  const tableRows = rows.map((r) => {
    const row: Record<string, unknown> = { key: r.key, label: r.label };
    for (const c of cols) {
      const cell = byKey.get(`${r.key}|${c.key}`);
      row[c.key] = !cell ? KIND_TEXT["not-computed"] : cell.kind === "severity" && cell.figure ? cell.figure : KIND_TEXT[cell.kind];
    }
    return row;
  });

  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={(w) => {
        const cell = Math.max(minCell, Math.min(maxCell, (w - left - 12) / cols.length));
        return top + rows.length * cell + 16;
      }}
      margin={{ top, right: 12, bottom: 16, left }}
      minWidth={left + cols.length * minCell + 12}
      keys={<Key lo={lo} hi={hi} />}
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[{ key: "label", header: rowTitle }, ...cols.map((c) => ({ key: c.key, header: c.label, align: "right" as const }))]}
          rows={tableRows}
        />
      }
    >
      {({ innerWidth }) => {
        const cell = Math.max(minCell, Math.min(maxCell, innerWidth / cols.length));
        return (
          <>
            <text className="mb-ax__label" x={0} y={-top + 14}>
              {colTitle}
            </text>
            <text className="mb-ax__label" x={-left} y={-top + 14 + 16}>
              {rowTitle}
            </text>
            {cols.map((c, j) => (
              <text
                key={c.key}
                className="mb-hg__col"
                transform={rotate ? `translate(${j * cell + cell / 2},${-8}) rotate(-50)` : `translate(${j * cell + cell / 2},${-8})`}
                textAnchor={rotate ? "start" : "middle"}
              >
                {c.label}
              </text>
            ))}
            {rows.map((r, i) => (
              <g key={r.key} transform={`translate(0,${i * cell})`}>
                <text className="mb-hg__row" x={-10} y={cell / 2} dy="0.32em" textAnchor="end">
                  {r.label}
                </text>
                {cols.map((c, j) => {
                  const hc = byKey.get(`${r.key}|${c.key}`) ?? { row: r.key, col: c.key, kind: "not-computed" as const };
                  const v = hc.figure?.value ?? null;
                  const severity = hc.kind === "severity" && v !== null ? color(v) : undefined;
                  const fill =
                    severity !== undefined
                      ? undefined
                      : hc.kind === "flat"
                        ? "url(#mb-fail-flat)"
                        : hc.kind === "unconverged"
                          ? "url(#mb-hatch-none)"
                          : undefined;
                  const label = `${r.label}, ${c.label}: ${hc.kind === "severity" && v !== null ? `${KIND_TEXT.severity} ${formatSeverity(v)}` : KIND_TEXT[hc.kind]}`;
                  const t = hc.kind === "severity" && v !== null && hi !== undefined && lo !== undefined && hi > lo ? (v - lo) / (hi - lo) : 1;
                  return (
                    <g key={c.key} {...(hc.figure ? sourceAttrs(hc.figure) : {})}>
                      <rect
                        className={`mb-hg__cell mb-hg__cell--${hc.kind}${hc.kind === "none-found" ? " mb-hg__nonefound" : ""}${hc.kind === "not-computed" ? " mb-hg__nc" : ""}`}
                        x={j * cell + 1}
                        y={1}
                        width={cell - 2}
                        height={cell - 2}
                        fill={fill}
                        style={severity !== undefined ? { fill: severity } : undefined}
                      >
                        <title>{label}</title>
                      </rect>
                      {showValues && hc.kind === "severity" && v !== null && cell >= 40 && (
                        <text className={`mb-hg__val${t < 0.55 ? " is-light" : ""}`} x={j * cell + cell / 2} y={cell / 2} dy="0.32em" textAnchor="middle">
                          {formatSeverity(v, 1)}
                        </text>
                      )}
                    </g>
                  );
                })}
              </g>
            ))}
          </>
        );
      }}
    </ChartFrame>
  );
}
