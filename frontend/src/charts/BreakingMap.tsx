/*
  BreakingMap: the funding lattice of the reference fund, one cell per funding point, shaded
  by the least severe failing shock a search FOUND there. A single ember ramp (tokens.css
  --sev-1 to --sev-5) runs from most fragile (fails at the smallest shock found) to most
  resilient (no failure found within the searched range). Other results get their own
  treatment, never a ramp step:
    fails with no market shock     full ember with a flat bar (the market did not move)
    negligible failure only        unfilled, ember outline and a small ember point
    no settled result              faint bone hatching
    not computed                   dashed outline, unfilled, "Not computed" in the readout
  A found shock is the least severe one found by a search, never a minimum or a guarantee;
  "no failure found within the searched range" never means the fund cannot fail.

  import { BreakingMap } from "../../charts";

  <BreakingMap
    title="Where the reference fund breaks"
    reading="Withdrawn overnight funding fails with no market shock at all."
    coordinates={reverse.fundingCoordinates}
    points={reverse.frontier.points}
    policy="waterfall"
    selectedKey={point} onSelect={setPoint} />

  Props
    title, reading, note, level   as ChartFrame
    coordinates   FundingCoordinate[] (data/reverse.ts): the six funding terms and their levels
    points        FrontierPoint[]: one per funding point; `levels` holds a level key per term
    policy        key into point.results ("waterfall", "buffer")
    rows          indices of the terms laid out down the side (default [0, 1]: overnight
                  rollover, then repo haircut); every other term runs across, outermost first
    bins          severity cut points of ramp steps 1 to 4 (default [2, 4, 6])
    selectedKey, onSelect   controlled selection; arrow keys move the selection, the pointer
                  selects on press; hovering shows a point in the readout without selecting it
    detail        (point, result) => node shown under the readout for the selected point (for
                  example a ShockCompass of result.shock)

  At 375px the lattice keeps a 600px plot and scrolls sideways inside its own focusable
  region; the readout and the legend stay at full width above and below it, and one quiet line
  under the title says the chart scrolls, only while it does.
*/
import type { KeyboardEvent, ReactNode } from "react";
import { useState } from "react";
import type { Figure } from "../data/core";
import type { FrontierPoint, FundingCoordinate, OutcomeKey, SearchResult } from "../data/reverse";
import { formatDay, formatSeverity } from "../ui/format";
import { sourceAttrs } from "../ui/Num";
import { ChartFrame, PlotSvg } from "./ChartFrame";
import { HatchDefs, useHatch } from "./glyphs";
import { textWidth, useWidth } from "./interaction";
import { ChartNum } from "./num";

/** Below this width the lattice keeps it and scrolls sideways. */
const MIN_WIDTH = 600;

type BreakingMapProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  coordinates: FundingCoordinate[];
  points: FrontierPoint[];
  policy: string;
  rows?: number[];
  bins?: [number, number, number];
  selectedKey?: string | null;
  onSelect?: (key: string) => void;
  detail?: (point: FrontierPoint, result: SearchResult | undefined) => ReactNode;
};

type Kind = OutcomeKey | "missing";

const KIND_WORDS: Record<Kind, string> = {
  failure_found: "Least severe failing shock found",
  flat_path_failure: "Fails with no market shock",
  numerical_only: "Negligible failure only",
  unconverged: "No settled result",
  no_failure_found: "No failure found within the searched range",
  not_computed: "Not computed",
  missing: "Not computed",
};

function kindOf(result: SearchResult | undefined): Kind {
  return result ? result.outcome.key : "missing";
}

/** Ramp step 1 (most fragile) to 4 for a found failure; 5 is "no failure found". */
function stepOf(severity: number, bins: [number, number, number]): 1 | 2 | 3 | 4 {
  if (severity < bins[0]) return 1;
  if (severity < bins[1]) return 2;
  if (severity < bins[2]) return 3;
  return 4;
}

/** Cartesian index of a point along a list of terms, outermost first. */
function indexAlong(point: FrontierPoint, coords: FundingCoordinate[], order: number[]): number {
  let idx = 0;
  order.forEach((c) => {
    const levels = coords[c].levels;
    const at = Math.max(0, levels.findIndex((l) => l.key === point.levels[c]));
    idx = idx * levels.length + at;
  });
  return idx;
}

function sizeAlong(coords: FundingCoordinate[], order: number[]): number {
  return order.reduce((n, c) => n * coords[c].levels.length, 1);
}

export function BreakingMap({
  title,
  reading,
  note,
  level,
  coordinates,
  points,
  policy,
  rows: rowCoords = [0, 1],
  bins = [2, 4, 6],
  selectedKey,
  onSelect,
  detail,
}: BreakingMapProps) {
  const colCoords = coordinates.map((_c, i) => i).filter((i) => !rowCoords.includes(i));
  const nRows = sizeAlong(coordinates, rowCoords);
  const nCols = sizeAlong(coordinates, colCoords);
  const grid: (FrontierPoint | undefined)[] = new Array(nRows * nCols).fill(undefined);
  points.forEach((p) => {
    grid[indexAlong(p, coordinates, rowCoords) * nCols + indexAlong(p, coordinates, colCoords)] = p;
  });

  const [ownSel, setOwnSel] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const selected = selectedKey !== undefined ? selectedKey : ownSel;
  const select = (key: string) => {
    if (selectedKey === undefined) setOwnSel(key);
    onSelect?.(key);
  };
  const shown = points.find((p) => p.key === (hover ?? selected)) ?? null;
  const shownResult = shown?.results[policy];

  const readout = shown ? <PointReadout point={shown} result={shownResult} /> : (
    <span className="mbc-readout__hint">Arrow keys or the pointer pick a funding point.</span>
  );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    const at = selected ? grid.findIndex((p) => p?.key === selected) : -1;
    let r = at < 0 ? 0 : Math.floor(at / nCols);
    let c = at < 0 ? 0 : at % nCols;
    if (at >= 0) {
      if (e.key === "ArrowRight") c = Math.min(nCols - 1, c + 1);
      else if (e.key === "ArrowLeft") c = Math.max(0, c - 1);
      else if (e.key === "ArrowDown") r = Math.min(nRows - 1, r + 1);
      else if (e.key === "ArrowUp") r = Math.max(0, r - 1);
      else if (e.key === "Home") c = 0;
      else if (e.key === "End") c = nCols - 1;
      else return;
    } else if (!["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const p = grid[r * nCols + c];
    if (p) select(p.key);
  };

  const sel = points.find((p) => p.key === selected);
  const hatch = useHatch();
  // The frame's own width, read outside the plot: when it is under the lattice's width the plot
  // scrolls sideways, and a quiet line under the title says so.
  const [boxRef, boxWidth] = useWidth<HTMLDivElement>();
  const scrolls = boxWidth > 0 && boxWidth < MIN_WIDTH;

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      minWidth={MIN_WIDTH}
      height={(w) => Math.round(headerHeight(colCoords.length) + nRows * cellSize(w, nCols, coordinates, rowCoords) + groupGaps(coordinates, rowCoords) + 8)}
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Funding point" },
          { key: "outcome", header: "Result" },
          { key: "severity", header: "Least severe shock found", align: "right" },
          { key: "day", header: "Day of the missed payment", align: "right" },
          { key: "obligation", header: "Payment missed" },
        ],
        rows: points.map((p) => {
          const res = p.results[policy];
          return {
            label: p.named ? `${p.named.label}: ${p.label}` : p.label,
            outcome: res ? res.outcome.label : "Not computed",
            severity: res?.severity ?? null,
            day: res?.binding?.day ?? null,
            obligation: res?.binding ? `${res.binding.obligation.label}, ${res.binding.counterparty.label}` : null,
          };
        }),
      }}
      controls={
        <>
          <div ref={boxRef}>{scrolls && <p className="mbc-scroll-hint">Scroll sideways to see the whole chart.</p>}</div>
          <MapLegend bins={bins} />
        </>
      }
    >
      {({ width, height, readoutId }) => {
        const cell = cellSize(width, nCols, coordinates, rowCoords);
        const rowLabelW = rowLabelWidth(coordinates, rowCoords);
        const top = headerHeight(colCoords.length);
        const margin = { top, right: 4, bottom: 8, left: rowLabelW };
        const gapAfterCol = (c: number) => groupOffset(c, coordinates, colCoords);
        const gapAfterRow = (r: number) => groupOffset(r, coordinates, rowCoords);
        const cx = (c: number) => c * cell + gapAfterCol(c);
        const cy = (r: number) => r * cell + gapAfterRow(r);
        const inner = cell - 3;
        const textFits = inner >= 38;
        return (
          <>
            <PlotSvg
              width={width}
              height={height}
              margin={margin}
              label={`${title}. Arrow keys move between funding points.`}
              describedBy={readoutId}
              focusable
              onKeyDown={keyDown}
              onLeave={() => setHover(null)}
              onBlur={() => setHover(null)}
              defs={<HatchDefs ids={hatch} />}
            >
              {() => (
                <>
                  <ColumnHeads
                    coordinates={coordinates}
                    order={colCoords}
                    cell={cell}
                    offset={gapAfterCol}
                    edge={scrolls ? boxWidth - margin.left : null}
                  />
                  <RowHeads coordinates={coordinates} order={rowCoords} cell={cell} offset={gapAfterRow} labelWidth={rowLabelW} />
                  {grid.map((p, i) => {
                    const r = Math.floor(i / nCols);
                    const c = i % nCols;
                    const x = cx(c);
                    const y = cy(r);
                    const res = p?.results[policy];
                    const kind = kindOf(res);
                    const isSel = !!p && p.key === selected;
                    const isHover = !!p && p.key === hover;
                    const sev = res?.severity;
                    const step = kind === "failure_found" && sev?.value !== null && sev?.value !== undefined ? stepOf(sev.value, bins) : null;
                    const fig: Figure | undefined = sev ?? res?.negligibleSeverity ?? res?.binding?.day;
                    return (
                      <g
                        key={p?.key ?? `empty-${i}`}
                        transform={`translate(${x},${y})`}
                        className={`mbc-bm-cell is-${kind}${isSel ? " is-selected" : ""}${isHover ? " is-hover" : ""}`}
                        {...(fig ? sourceAttrs(fig) : {})}
                        onPointerEnter={() => p && setHover(p.key)}
                        onPointerDown={() => p && select(p.key)}
                      >
                        <CellMark kind={kind} step={step} size={inner} hatch={hatch.faint} />
                        {step !== null && step <= 3 && textFits && sev?.value !== null && sev?.value !== undefined && (
                          <text className={`mbc-bm-value mb-figure is-step-${step}`} x={inner / 2} y={inner / 2} dy="0.35em" textAnchor="middle">
                            {formatSeverity(sev.value, 1)}
                          </text>
                        )}
                        {(isSel || isHover) && (
                          <rect className={isSel ? "mbc-bm-focus" : "mbc-bm-hover"} x={-2.5} y={-2.5} width={inner + 5} height={inner + 5} rx={3} />
                        )}
                      </g>
                    );
                  })}
                </>
              )}
            </PlotSvg>
            {sel && detail && <div className="mbc-bm-detail">{detail(sel, sel.results[policy])}</div>}
          </>
        );
      }}
    </ChartFrame>
  );
}

function CellMark({ kind, step, size, hatch }: { kind: Kind; step: number | null; size: number; hatch: string }) {
  switch (kind) {
    case "failure_found":
      return <rect className={`mbc-bm-fill is-step-${step ?? 4}`} width={size} height={size} rx={2} />;
    case "flat_path_failure":
      return (
        <>
          <rect className="mbc-bm-fill is-flat" width={size} height={size} rx={2} />
          <line className="mbc-bm-flatbar" x1={size * 0.26} x2={size * 0.74} y1={size / 2} y2={size / 2} />
        </>
      );
    case "numerical_only":
      return (
        <>
          <rect className="mbc-bm-neg" x={1} y={1} width={size - 2} height={size - 2} rx={2} />
          <circle className="mbc-bm-negdot" cx={size / 2} cy={size / 2} r={Math.max(1.6, size * 0.09)} />
        </>
      );
    case "unconverged":
      return (
        <>
          <rect className="mbc-bm-unsettled" width={size} height={size} rx={2} />
          <rect width={size} height={size} rx={2} fill={`url(#${hatch})`} />
        </>
      );
    case "no_failure_found":
      return <rect className="mbc-bm-fill is-step-5" width={size} height={size} rx={2} />;
    default:
      return <rect className="mbc-bm-none" x={0.75} y={0.75} width={size - 1.5} height={size - 1.5} rx={2} />;
  }
}

/** Shared cell size: the lattice fills the width left after the row labels. */
function cellSize(width: number, nCols: number, coords: FundingCoordinate[], rowOrder: number[]): number {
  const colOrder = coords.map((_c, i) => i).filter((i) => !rowOrder.includes(i));
  const gaps = groupOffset(nCols - 1, coords, colOrder);
  const avail = width - rowLabelWidth(coords, rowOrder) - 8 - gaps;
  return Math.max(20, Math.min(46, Math.floor(avail / nCols)));
}

/** Extra space before index i: 6px at every change of an outer group, 2px more per tier. */
function groupOffset(i: number, coords: FundingCoordinate[], order: number[]): number {
  let off = 0;
  let span = sizeAlong(coords, order);
  order.slice(0, -1).forEach((c, tier) => {
    span /= coords[c].levels.length;
    const breaks = Math.floor(i / span);
    off += breaks * (tier === 0 ? 10 : tier === 1 ? 6 : 3);
  });
  return off;
}

function groupGaps(coords: FundingCoordinate[], order: number[]): number {
  return groupOffset(sizeAlong(coords, order) - 1, coords, order);
}

function headerHeight(tiers: number): number {
  return 18 + tiers * 17;
}

function rowLabelWidth(coords: FundingCoordinate[], order: number[]): number {
  const words = order.flatMap((c) => coords[c].levels.map((l) => l.label));
  // Column term names are printed in this margin too, beside their header tier.
  const colTitles = coords.filter((_c, i) => !order.includes(i)).map((c) => c.label);
  const levelW = Math.max(...words.map((w) => textWidth(w, 11.5)));
  const titleW = Math.max(...colTitles.map((t) => textWidth(t, 11)));
  return Math.ceil(Math.max(titleW + 14, levelW * order.length + 18 * (order.length - 1) + 18));
}

/**
  Column heads, one tier per term across. `edge` is the right edge of the plot on screen before
  any sideways scrolling (null when the plot fits): a head whose group runs past it is set in
  the part of the group on screen when it fits there, otherwise in the part off screen, so no
  head is cut in half by the edge of the box.
*/
function ColumnHeads({
  coordinates,
  order,
  cell,
  offset,
  edge,
}: {
  coordinates: FundingCoordinate[];
  order: number[];
  cell: number;
  offset: (c: number) => number;
  edge: number | null;
}) {
  const total = sizeAlong(coordinates, order);
  let span = total;
  return (
    <g aria-hidden="true">
      {order.map((c, tier) => {
        const levels = coordinates[c].levels;
        span /= levels.length;
        const y = -headerHeight(order.length) + 14 + tier * 17;
        const groups = total / span;
        const out: ReactNode[] = [];
        for (let g = 0; g < groups; g += 1) {
          const first = g * span;
          const last = first + span - 1;
          const x0 = first * cell + offset(first);
          const x1 = last * cell + offset(last) + cell - 3;
          const lvl = levels[g % levels.length];
          const text = lvl.label;
          const tw = textWidth(text, 11);
          const fits = tw <= x1 - x0 + 2;
          let hx = (x0 + x1) / 2;
          if (edge !== null && hx - tw / 2 < edge + 1 && hx + tw / 2 > edge - 1) {
            // Ends just inside the edge if the group holds it there, otherwise starts just past it.
            const inside = edge - 2 - tw / 2;
            hx = inside - tw / 2 >= x0 - 2 ? inside : edge + 2 + tw / 2;
          }
          out.push(
            <g key={`${c}-${g}`}>
              {span > 1 && <line className="mbc-bm-span" x1={x0} x2={x1} y1={y + 5} y2={y + 5} />}
              {fits && (
                <text className="mbc-bm-head" x={hx} y={y} textAnchor="middle" {...(lvl.value ? sourceAttrs(lvl.value) : {})}>
                  {text}
                </text>
              )}
            </g>,
          );
        }
        return (
          <g key={c}>
            {out}
            <text className="mbc-bm-term" x={-8} y={y} textAnchor="end">
              {coordinates[c].label}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function RowHeads({
  coordinates,
  order,
  cell,
  offset,
  labelWidth,
}: {
  coordinates: FundingCoordinate[];
  order: number[];
  cell: number;
  offset: (r: number) => number;
  labelWidth: number;
}) {
  const total = sizeAlong(coordinates, order);
  const colW = (labelWidth - 12) / order.length;
  let span = total;
  return (
    <g aria-hidden="true">
      {order.map((c, tier) => {
        const levels = coordinates[c].levels;
        span /= levels.length;
        const x = -labelWidth + tier * colW;
        const out: ReactNode[] = [];
        for (let g = 0; g < total / span; g += 1) {
          const first = g * span;
          const last = first + span - 1;
          const y0 = first * cell + offset(first);
          const y1 = last * cell + offset(last) + cell - 3;
          out.push(
            <g key={`${c}-${g}`}>
              {span > 1 && <line className="mbc-bm-span" x1={x + colW - 8} x2={x + colW - 8} y1={y0} y2={y1} />}
              <text
                className="mbc-bm-head is-row"
                x={x}
                y={span > 1 ? y0 + 6 : (y0 + y1) / 2}
                dy={span > 1 ? "0.5em" : "0.35em"}
                {...(levels[g % levels.length].value ? sourceAttrs(levels[g % levels.length].value as Figure) : {})}
              >
                {levels[g % levels.length].label}
              </text>
            </g>,
          );
        }
        return <g key={c}>{out}</g>;
      })}
      <text className="mbc-bm-term" x={-labelWidth} y={-8}>
        {order.map((c) => coordinates[c].label.replace(" on day 5", "")).join(", then ")}
      </text>
    </g>
  );
}

function PointReadout({ point, result }: { point: FrontierPoint; result: SearchResult | undefined }) {
  const kind = kindOf(result);
  return (
    <>
      <span className="mbc-readout__name">
        <strong>{point.named ? point.named.label : "Funding point"}</strong>
      </span>
      <span className="mbc-bm-terms">{point.label}</span>
      <span className={kind === "flat_path_failure" || kind === "failure_found" ? "is-ember" : undefined}>
        {result ? result.outcome.label : KIND_WORDS.missing}
      </span>
      {kind === "failure_found" && result?.severity && (
        <span>
          Least severe shock found <ChartNum figure={result.severity} digits={2} />
        </span>
      )}
      {kind === "unconverged" && result?.severity && (
        <span>
          Last failure before the search stopped <ChartNum figure={result.severity} digits={2} />
        </span>
      )}
      {kind === "numerical_only" && result?.negligibleSeverity && (
        <span>
          Under USD 1 unpaid at <ChartNum figure={result.negligibleSeverity} digits={2} />
        </span>
      )}
      {result?.binding && (
        <span>
          {result.binding.obligation.label} to {result.binding.counterparty.label},{" "}
          <span className="mb-figure" {...sourceAttrs(result.binding.day)}>
            {formatDay(result.binding.day.value ?? 0)}
          </span>
        </span>
      )}
      {result?.binding?.unmet && (
        <span className="is-ember">
          Short by <ChartNum figure={result.binding.unmet} digits={(result.binding.unmet.value ?? 0) < 0.01 ? 4 : 2} />
        </span>
      )}
    </>
  );
}

/** The compact direct legend: one swatch per treatment, in words. */
function MapLegend({ bins }: { bins: [number, number, number] }) {
  const sw = (cls: string, extra?: ReactNode) => (
    <svg className="mbc-bm-swatch" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      <rect className={cls} x={cls === "mbc-bm-neg" || cls === "mbc-bm-none" ? 1 : 0} y={cls === "mbc-bm-neg" || cls === "mbc-bm-none" ? 1 : 0} width={cls === "mbc-bm-neg" || cls === "mbc-bm-none" ? 12 : 14} height={cls === "mbc-bm-neg" || cls === "mbc-bm-none" ? 12 : 14} rx={2} />
      {extra}
    </svg>
  );
  const b = bins.map((v) => formatSeverity(v, 0));
  return (
    <div className="mbc-bm-legend">
      <span className="mbc-bm-legend__ramp">
        <span className="mbc-bm-legend__title">Least severe failing shock found, severity</span>
        <span className="mbc-bm-legend__steps">
          {[1, 2, 3, 4].map((s, i) => (
            <span key={s}>
              {sw(`mbc-bm-fill is-step-${s}`)}
              <span className="mb-figure">{i === 0 ? `under ${b[0]}` : i === 3 ? `${b[2]}+` : `${b[i - 1]} to ${b[i]}`}</span>
            </span>
          ))}
        </span>
      </span>
      <span>
        {sw("mbc-bm-fill is-flat", <line className="mbc-bm-flatbar" x1={4} x2={10} y1={7} y2={7} />)}
        {KIND_WORDS.flat_path_failure}
      </span>
      <span>
        {sw("mbc-bm-neg", <circle className="mbc-bm-negdot" cx={7} cy={7} r={1.8} />)}
        {KIND_WORDS.numerical_only}
      </span>
      <span>
        {sw("mbc-bm-unsettled")}
        {KIND_WORDS.unconverged}
      </span>
      <span>
        {sw("mbc-bm-fill is-step-5")}
        {KIND_WORDS.no_failure_found}
      </span>
      <span>
        {sw("mbc-bm-none")}
        {KIND_WORDS.not_computed}
      </span>
    </div>
  );
}
