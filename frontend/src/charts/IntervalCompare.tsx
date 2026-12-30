/*
  IntervalCompare: point estimates with their 95% intervals, one row per policy or contract
  term, in a fixed or sorted order.

  import { IntervalCompare } from "../../charts";

  <IntervalCompare
    title="Share of trials with a missed payment"
    reading="Buffer and Borrowed buffer fail least; Never sells fails most."
    rows={cells.map((c) => ({ key: c.policy.key, label: c.policy.label, policy: c.policy.key, figure: c.failure.contractual }))}
    selectedKey="buffer" onSelect={setPolicy} order="descending" scale="sqrt" scaleControl />

  Props
    title, reading, note, level      as ChartFrame
    rows          { key, label, figure, policy?, sublabel? }[]; figure is a share, rate, pp or
                  USD m Figure with lower/upper (status computed, no_failure_observed or
                  not_computed)
    order         "fixed" (as given, default) | "ascending" | "descending"
    scale         "linear" | "sqrt" | "log" for shares (default "linear"); signed figures
                  (pp, or any negative value) always use a linear scale through zero
    scaleControl  shows a Linear / Square root / Log switch (uncontrolled unless onScaleChange)
    onScaleChange controlled scale changes
    selectedKey   the emphasised row (full ink); the others recede
    onSelect      row click, Enter or Space selects (Not computed rows cannot be selected)
    reference     { value, label } vertical rule, such as the reference case
    axisTitle     overrides the words of the axis title (the scale words are always added)

  A row with no failure observed shows a square at zero, its one-sided upper bound as a dashed
  span, and the words "No failure observed, 0 of N, upper bound X" under it. A Not computed row
  shows the words in an outlined, unfilled tag and is not selectable.

  Keyboard: the plot is one tab stop; up and down arrows move between rows with an exact
  readout; Enter selects. At 375px the labels move above their interval and the value text
  sits under the line.
*/
import { motion } from "motion/react";
import { useState, type KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import { formatOutOf } from "../ui/format";
import { sourceAttrs } from "../ui/Num";
import { ChartNum, rangeText, valueText } from "./num";
import { AxisX } from "./Axis";
import { ChartFrame, PlotSvg } from "./ChartFrame";
import { figureGloss } from "./gloss";
import { stepKey, textWidth, useActive } from "./interaction";
import { HSpan, Marker, PolicySwatch } from "./glyphs";
import { scaleWords, shareScale, signedScale, type ScaleKind } from "./scales";
import { ChartToggle } from "./Toggle";
import { DUR_STATE, EASE, numTick, pctTick, policyStyle } from "./theme";

export type IntervalRow = {
  key: string;
  label: string;
  figure: Figure;
  policy?: string;
  sublabel?: string;
};

type IntervalCompareProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  rows: IntervalRow[];
  order?: "fixed" | "ascending" | "descending";
  scale?: ScaleKind;
  scaleControl?: boolean;
  onScaleChange?: (kind: ScaleKind) => void;
  selectedKey?: string;
  onSelect?: (key: string) => void;
  reference?: { value: number; label: string };
  axisTitle?: string;
};

const isNone = (f: Figure) => f.status === "not_computed" || f.status === "not_applicable" || f.status === "unconverged" || (f.status === "computed" && f.value === null);

function sortValue(f: Figure): number {
  if (isNone(f)) return Number.POSITIVE_INFINITY;
  return f.value ?? 0;
}

export function IntervalCompare({
  title,
  reading,
  note,
  level,
  rows,
  order = "fixed",
  scale: scaleIn = "linear",
  scaleControl = false,
  onScaleChange,
  selectedKey,
  onSelect,
  reference,
  axisTitle,
}: IntervalCompareProps) {
  const [ownScale, setOwnScale] = useState<ScaleKind>(scaleIn);
  const kind = onScaleChange ? scaleIn : ownScale;
  const setKind = (k: ScaleKind) => (onScaleChange ? onScaleChange(k) : setOwnScale(k));

  const sorted =
    order === "fixed"
      ? rows
      : [...rows].sort((a, b) => {
          const av = sortValue(a.figure);
          const bv = sortValue(b.figure);
          if (av === Infinity || bv === Infinity) return av === bv ? 0 : av === Infinity ? 1 : -1;
          return order === "ascending" ? av - bv : bv - av;
        });

  const unit = rows.find((r) => !isNone(r.figure))?.figure.unit ?? "share";
  const signed = unit === "pp" || rows.some((r) => (r.figure.lower ?? r.figure.value ?? 0) < 0);
  const isShare = unit === "share" || unit === "rate" || unit === "pp";
  const [active, setActive] = useActive(sorted.length);
  const focusIndex = active ?? Math.max(0, sorted.findIndex((r) => r.key === selectedKey));
  const shown = sorted[focusIndex];

  const words = axisTitle ?? (unit === "pp" ? "Change, percentage points" : unit === "usd_m" ? "USD millions" : "Share of trials, %");

  const readout = shown ? <RowReadout row={shown} /> : null;

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    if ((e.key === "Enter" || e.key === " ") && onSelect && active !== null) {
      e.preventDefault();
      const row = sorted[active];
      if (row && !isNone(row.figure)) onSelect(row.key);
      return;
    }
    const next = stepKey(e, active, sorted.length, { vertical: true });
    if (next !== undefined) setActive(next);
  };

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      controls={
        scaleControl && !signed ? (
          <ChartToggle
            label="Scale"
            value={kind}
            onChange={setKind}
            options={[
              { value: "linear", label: "Linear" },
              { value: "sqrt", label: "Square root" },
              { value: "log", label: "Log" },
            ]}
          />
        ) : undefined
      }
      height={(w) => sorted.length * (w < 560 ? 64 : 48) + 70}
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Case" },
          { key: "estimate", header: "Estimate with 95% interval", align: "right", num: { interval: true } },
          { key: "count", header: "Events", align: "right" },
        ],
        rows: sorted.map((r) => ({
          label: r.label,
          estimate: r.figure,
          count:
            r.figure.events !== undefined && r.figure.trials !== undefined ? (
              <span {...sourceAttrs(r.figure, "count")}>{formatOutOf(r.figure.events, r.figure.trials)}</span>
            ) : null,
        })),
      }}
    >
      {({ width, readoutId }) => {
        const narrow = width < 560;
        const labelW = narrow ? 0 : Math.min(width * 0.36, Math.max(120, ...sorted.map((r) => textWidth(r.sublabel ? `${r.label} ${r.sublabel}` : r.label, 13) + 34)));
        const rowH = narrow ? 64 : 48;
        // Narrow rows keep an 8px inset so a mark at zero (a dot, or the square of a row with no
        // failure observed) stays whole; their labels still start at the svg's left edge.
        const margin = { top: reference ? 26 : 10, right: narrow ? 12 : 96, bottom: 52, left: narrow ? 8 : labelW + 16 };
        const plotW = width - margin.left - margin.right;
        const finite = sorted.filter((r) => !isNone(r.figure)).map((r) => r.figure);
        const hi = Math.max(...finite.map((f) => f.upper ?? f.value ?? 0), reference?.value ?? 0, 1e-6);
        const lo = Math.min(...finite.map((f) => f.lower ?? f.value ?? 0), reference?.value ?? 0, 0);
        const minPos = Math.min(...finite.map((f) => (f.lower && f.lower > 0 ? f.lower : f.value && f.value > 0 ? f.value : Infinity)));
        const sc = signed ? signedScale(lo, hi, plotW) : shareScale(kind, hi, plotW, Number.isFinite(minPos) ? minPos : 0);
        const tickFmt = isShare ? pctTick : numTick;
        const height = sorted.length * rowH + margin.top + margin.bottom;

        return (
          <PlotSvg
            width={width}
            height={height}
            margin={margin}
            label={`${title}. Up and down arrows move between rows.`}
            describedBy={readoutId}
            focusable
            onKeyDown={keyDown}
            onPointer={(_, y) => setActive(Math.floor(y / rowH))}
            onLeave={() => setActive(null)}
            onBlur={() => setActive(null)}
          >
            {({ w, h }) => (
              <>
                <AxisX
                  scale={sc.x}
                  ticks={sc.ticks}
                  y={h}
                  width={w}
                  format={(v) => (sc.kind === "log" && v === 0 ? "0" : tickFmt(v))}
                  title={`${words}${scaleWords(sc.kind)}`}
                  titleX={narrow ? -margin.left : 0}
                  grid
                  gridTo={0}
                />
                {sc.kind === "log" && (
                  <path className="mbc-baseline" d={`M${sc.zeroLane / 2 - 4},${h + 4}l4,-8M${sc.zeroLane / 2},${h + 4}l4,-8`} fill="none" />
                )}
                {(signed || reference) && (
                  <g>
                    {signed && <line className="mbc-baseline" x1={sc.x(0)} x2={sc.x(0)} y1={-6} y2={h} />}
                    {reference && (
                      <g>
                        <line className="mbc-cursor" x1={sc.x(reference.value)} x2={sc.x(reference.value)} y1={-8} y2={h} />
                        <text className="mbc-annot" x={sc.x(reference.value)} y={-14} textAnchor="middle">
                          {reference.label}
                        </text>
                      </g>
                    )}
                  </g>
                )}
                {sorted.map((row, i) => {
                  const f = row.figure;
                  const emph = selectedKey === undefined || selectedKey === row.key;
                  const hot = active === i;
                  const shape = row.policy ? policyStyle(row.policy).shape : "circle";
                  const cy = narrow ? 34 : 20;
                  const none = isNone(f);
                  const nfo = f.status === "no_failure_observed";
                  const tone = emph ? "" : " is-recede";
                  return (
                    <motion.g
                      key={row.key}
                      initial={false}
                      animate={{ y: i * rowH }}
                      transition={{ duration: DUR_STATE, ease: EASE }}
                      onClick={() => onSelect && !none && onSelect(row.key)}
                      style={{ cursor: onSelect && !none ? "pointer" : undefined }}
                    >
                      <rect className="mbc-hit" x={-margin.left} y={0} width={width} height={rowH} />
                      {hot && <rect x={-margin.left} y={2} width={width} height={rowH - 4} className="mbc-rowhot" />}
                      <text
                        className={`mbc-label${narrow ? " mbc-halo" : ""}${emph ? " is-strong" : " is-muted"}`}
                        x={-margin.left}
                        y={narrow ? 14 : cy}
                        dy={narrow ? 0 : "0.34em"}
                      >
                        {row.label}
                        {row.sublabel && <tspan className="mbc-sub"> {row.sublabel}</tspan>}
                      </text>
                      {none ? (
                        <g>
                          <rect className="mbc-none-box" x={sc.x(0)} y={cy - 11} width={textWidth("Not computed", 12) + 18} height={22} rx={4} />
                          <text className="mbc-none-text" x={sc.x(0) + 9} y={cy} dy="0.34em">
                            {f.status === "unconverged" ? "No settled result" : f.status === "not_applicable" ? "Not applicable" : "Not computed"}
                          </text>
                        </g>
                      ) : nfo ? (
                        <g className={emph ? "" : "is-recede-g"}>
                          {f.upper !== undefined && (
                            <HSpan x0={sc.x(0)} x1={sc.x(f.upper)} y={cy} dash="3 3" className={`mbc-interval${tone}`} />
                          )}
                          <rect x={sc.x(0) - 4} y={cy - 4} width={8} height={8} className={emph ? "mbc-zero" : "mbc-zero is-recede"} />
                          <text className="mbc-value mbc-halo is-muted" x={sc.x(0)} y={cy + 19} {...sourceAttrs(f, "bound")}>
                            No failure observed, {formatOutOf(0, f.trials ?? 0)}
                            {f.upper !== undefined ? `, upper bound ${valueText(f, f.upper)}` : ""}
                          </text>
                        </g>
                      ) : (
                        <g>
                          {f.lower !== undefined && f.upper !== undefined && (
                            <HSpan x0={sc.x(f.lower)} x1={sc.x(f.upper)} y={cy} className={`mbc-interval${tone}`} />
                          )}
                          <motion.g initial={false} animate={{ x: sc.x(f.value ?? 0) }} transition={{ duration: DUR_STATE, ease: EASE }}>
                            <g style={{ color: emph ? "var(--ink)" : "var(--series-off)" }} {...sourceAttrs(f)}>
                              <Marker shape={shape} x={0} y={cy} size={hot ? 11 : 9} />
                            </g>
                          </motion.g>
                          <ValueText f={f} x={sc.x(f.upper ?? f.value ?? 0) + 10} narrow={narrow} cy={cy} xLo={sc.x(f.lower ?? f.value ?? 0)} w={w} emph={emph} />
                        </g>
                      )}
                    </motion.g>
                  );
                })}
              </>
            )}
          </PlotSvg>
        );
      }}
    </ChartFrame>
  );
}

function ValueText({ f, x, narrow, cy, xLo, w, emph }: { f: Figure; x: number; narrow: boolean; cy: number; xLo: number; w: number; emph: boolean }) {
  const text = valueText(f, f.value ?? 0);
  const tw = textWidth(text, 11.5, true);
  if (narrow) {
    return (
      <text className={`mbc-value mbc-halo mb-figure${emph ? "" : " is-muted"}`} x={Math.min(Math.max(0, xLo), w - tw)} y={cy + 19} {...sourceAttrs(f)}>
        {text}
      </text>
    );
  }
  const right = x + tw <= w + 90;
  return (
    <text
      className={`mbc-value mbc-halo mb-figure${emph ? "" : " is-muted"}`}
      x={right ? x : xLo - 10}
      y={cy}
      dy="0.34em"
      textAnchor={right ? "start" : "end"}
      {...sourceAttrs(f)}
    >
      {text}
    </text>
  );
}

function RowReadout({ row }: { row: IntervalRow }) {
  const f = row.figure;
  const gloss = figureGloss(f);
  return (
    <>
      <span className="mbc-readout__name">
        {row.policy && <PolicySwatch policy={row.policy} />}
        <strong>{row.label}</strong>
      </span>
      <ChartNum figure={f} />
      {f.lower !== undefined && f.upper !== undefined && f.status === "computed" && (
        <span {...sourceAttrs(f, "interval")}>95% interval {rangeText(f)}</span>
      )}
      {f.events !== undefined && f.trials !== undefined && f.status === "computed" && (
        <span {...sourceAttrs(f, "count")}>{formatOutOf(f.events, f.trials)}</span>
      )}
      {gloss && <span {...sourceAttrs(f, "gloss")}>{gloss}</span>}
      {isNone(f) && f.note && <span className="mbc-readout__hint">{withoutStatusLead(f.note)}</span>}
    </>
  );
}

/** A dataset note without its leading status words, which the readout already shows. */
function withoutStatusLead(note: string): string {
  const rest = note.replace(/^(Not computed|Not applicable|No settled result)\s*:\s*/i, "");
  return rest.charAt(0).toUpperCase() + rest.slice(1);
}
