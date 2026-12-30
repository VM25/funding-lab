/*
  Distribution: where the outcomes of many trials fall on one value axis, with the values that
  matter marked (median, mean, the 1-in-20 and 1-in-100 lower tail) and a threshold line, such
  as zero headroom, below which a payment is missed.

  Two variants:
    "strip"      one row per case: a thin rule from the lowest to the highest marked value,
                 each mark with its 95% interval as a faint band; marks below the threshold
                 are ember. Works with quantiles alone (what the stress results publish).
    "ridgeline"  rows with `bins` draw their histogram as a filled ridge above the strip, for
                 comparing the shape across policies. Rows without bins fall back to strips.

  import { Distribution } from "../../charts";

  <Distribution
    title="Lowest headroom over the 30 days"
    reading="Half the trials keep more than USD 8.8m; 1 in 100 keeps less than USD 2.9m."
    rows={[{ key: "waterfall", label: "Waterfall", policy: "waterfall", marks: [
      { key: "q01", label: "1 in 100 lower", figure: h.q01 },
      { key: "q05", label: "1 in 20 lower", figure: h.q05 },
      { key: "median", label: "Median", figure: h.median },
      { key: "mean", label: "Mean", figure: h.mean },
    ] }]}
    threshold={{ value: 0, label: "Below zero: a payment missed" }}
    axisTitle="Lowest headroom, USD millions" selectedKey="waterfall" />

  Props
    title, reading, note, level   as ChartFrame
    rows          { key, label, policy?, marks: { key, label, figure }[], bins?: { x0, x1, share }[] }[]
                  mark keys "median" and "mean" are drawn as the policy marker and a bar;
                  any other key is a tail tick
    threshold     { value, label } vertical ember rule
    variant       "strip" (default) | "ridgeline"
    axisTitle     words and unit of the value axis
    selectedKey   emphasised row; mark labels are written on that row only
    onSelect

  At 375px every row keeps its label above the strip, mark labels move into the readout and
  the axis keeps three ticks. Wider, the right margin holds the widest median value, so each
  value sits right of its own strip. Gridlines and the threshold stop short of every word.
*/
import { motion } from "motion/react";
import type { KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import { sourceAttrs } from "../ui/Num";
import { AxisX } from "./Axis";
import {
  exactTick,
  textHole,
  ticksAtLeast,
  VRule,
  type Hole,
} from "./ChangeBars";
import { ChartFrame, PlotSvg, useFrame } from "./ChartFrame";
import { stepKey, textWidth, useActive } from "./interaction";
import { Marker, PolicySwatch } from "./glyphs";
import { ChartNum, valueText } from "./num";
import { DUR_STATE, EASE, numTick, pctTick, policyStyle } from "./theme";

export type DistMark = { key: string; label: string; figure: Figure };
export type DistRow = {
  key: string;
  label: string;
  policy?: string;
  marks: DistMark[];
  bins?: { x0: number; x1: number; share: number }[];
};

type DistributionProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  rows: DistRow[];
  threshold?: { value: number; label: string };
  variant?: "strip" | "ridgeline";
  axisTitle: string;
  selectedKey?: string;
  onSelect?: (key: string) => void;
};

const val = (f: Figure) =>
  f.status === "computed" && f.value !== null ? f.value : null;

const medianText = (row: DistRow) => {
  const med = row.marks.find((m) => m.key === "median");
  const mv = med ? val(med.figure) : null;
  return med && mv !== null
    ? { figure: med.figure, text: valueText(med.figure, mv) }
    : null;
};

/**
 * Left edge of the threshold words above the plot: beside the rule on the side with more room,
 * on the other side when they do not fit, and kept inside the figure when neither side holds
 * them. They sit above the rule's top end, so the rule never crosses them.
 */
function thresholdLabelX(
  tx: number,
  label: string,
  w: number,
  margin: { left: number; right: number },
): number {
  // Bold words run a few percent wider than the weight-500 measure.
  const tw = textWidth(label, 12) * 1.05;
  const lo = -margin.left;
  const hi = w + margin.right;
  const right = tx + 6;
  const left = tx - 6 - tw;
  const fitsRight = right + tw <= hi;
  const fitsLeft = left >= lo;
  if (tx < w / 2 ? fitsRight : !fitsLeft && fitsRight) return right;
  if (fitsLeft) return left;
  return Math.max(lo, hi - tw);
}

/** Where a row's words go, so the rules can stop short of them. */
type StripLayout = { cy: number; up: Set<string>; holes: Hole[] };

function stripLayout(
  row: DistRow,
  i: number,
  rowH: number,
  x: (v: number) => number,
  narrow: boolean,
  ridge: boolean,
  showLabels: boolean,
): StripLayout {
  const cy = narrow ? rowH - 22 : ridge ? rowH - 22 : rowH / 2 + 4;
  const top = i * rowH;
  const holes: Hole[] = [];
  const up = new Set<string>();
  if (narrow) holes.push(textHole(0, textWidth(row.label, 12), top + 14));
  const values = row.marks
    .map((m) => val(m.figure))
    .filter((v): v is number => v !== null);
  let lastLabelRight = -Infinity;
  for (const m of row.marks) {
    const v = val(m.figure);
    if (v === null) continue;
    const lx = x(v);
    const tw = textWidth(m.label, 12);
    if (showLabels && lx - tw / 2 > lastLabelRight + 6) {
      lastLabelRight = lx + tw / 2;
      up.add(m.key);
      holes.push(textHole(lx - tw / 2, tw, top + cy - 14));
    }
  }
  const med = medianText(row);
  if (!narrow && med && values.length)
    holes.push(
      textHole(
        x(Math.max(...values)) + 10,
        textWidth(med.text, 11.5, true),
        top + cy + 4,
        11.5,
      ),
    );
  if (row.marks.every((m) => val(m.figure) === null)) {
    const none =
      row.marks[0]?.figure.status === "not_applicable"
        ? "Not applicable"
        : "Not computed";
    holes.push(textHole(0, textWidth(none, 12), top + cy + 4));
  }
  return { cy, up, holes };
}

export function Distribution({
  title,
  reading,
  note,
  level,
  rows,
  threshold,
  variant = "strip",
  axisTitle,
  selectedKey,
  onSelect,
}: DistributionProps) {
  const [active, setActive] = useActive(rows.length);
  const shownRow =
    rows[
      active ??
        Math.max(
          0,
          rows.findIndex((r) => r.key === selectedKey),
        )
    ];
  const ridge = variant === "ridgeline" && rows.some((r) => r.bins?.length);

  const readout = shownRow ? (
    <>
      <span className="mbc-readout__name">
        {shownRow.policy && <PolicySwatch policy={shownRow.policy} />}
        <strong>{shownRow.label}</strong>
      </span>
      {shownRow.marks.map((m) => (
        <span
          key={m.key}
          className={
            threshold && (val(m.figure) ?? 0) < threshold.value
              ? "is-ember"
              : undefined
          }
        >
          {m.label} <ChartNum figure={m.figure} />
        </span>
      ))}
    </>
  ) : null;

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    if ((e.key === "Enter" || e.key === " ") && onSelect && active !== null) {
      e.preventDefault();
      onSelect(rows[active].key);
      return;
    }
    const next = stepKey(e, active, rows.length, { vertical: true });
    if (next !== undefined) setActive(next);
  };

  const markKeys = rows[0]?.marks.map((m) => m.key) ?? [];

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      height={(w) => rows.length * (ridge ? 92 : w < 560 ? 70 : 58) + 80}
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Case" },
          ...markKeys.map((k) => ({
            key: k,
            header: rows[0].marks.find((m) => m.key === k)?.label ?? k,
            align: "right" as const,
            num: { interval: true },
          })),
        ],
        rows: rows.map((r) => {
          const out: Record<string, Figure | string> = { label: r.label };
          r.marks.forEach((m) => (out[m.key] = m.figure));
          return out;
        }),
      }}
    >
      {({ width, readoutId }) => {
        const narrow = width < 560;
        const rowH = ridge ? 92 : narrow ? 70 : 58;
        const labelW = narrow
          ? 0
          : Math.min(
              200,
              Math.max(...rows.map((r) => textWidth(r.label, 13))) + 34,
            );
        // Wider than 375px the median value is written right of its strip: the margin holds the widest.
        const valueW = narrow
          ? 0
          : Math.max(
              0,
              ...rows.map((r) =>
                textWidth(medianText(r)?.text ?? "", 11.5, true),
              ),
            );
        const margin = {
          top: 34,
          right: narrow ? 14 : Math.max(24, Math.ceil(valueW) + 16),
          bottom: 52,
          left: labelW + (narrow ? 4 : 0),
        };
        const height = rows.length * rowH + margin.top + margin.bottom;
        const all = rows
          .flatMap((r) =>
            r.marks.flatMap((m) => [
              m.figure.lower,
              m.figure.upper,
              val(m.figure),
            ]),
          )
          .filter((v): v is number => v !== null && v !== undefined);
        const binsX = rows.flatMap((r) =>
          (r.bins ?? []).flatMap((b) => [b.x0, b.x1]),
        );
        const lo0 = Math.min(...all, ...binsX, threshold?.value ?? Infinity);
        const hi0 = Math.max(...all, ...binsX, threshold?.value ?? -Infinity);
        const pad = (hi0 - lo0 || 1) * 0.06;
        // At least three ticks: a wide step could leave the axis with a lone "0".
        const ticks = ticksAtLeast(lo0 - pad, hi0 + pad, narrow ? 3 : 5);
        const d0 = Math.min(lo0 - pad, ticks[0]);
        const d1 = Math.max(hi0 + pad, ticks[ticks.length - 1]);
        const unit = rows[0]?.marks[0]?.figure.unit;
        const fmt =
          unit === "share" || unit === "rate"
            ? exactTick(pctTick, 100)
            : exactTick(numTick);
        return (
          <PlotSvg
            width={width}
            height={height}
            margin={margin}
            label={`${title}. Up and down arrows move between rows.`}
            describedBy={readoutId}
            focusable
            onKeyDown={keyDown}
            onPointer={(_, py) => setActive(Math.floor(py / rowH))}
            onLeave={() => setActive(null)}
          >
            {({ w, h }) => {
              const x = (v: number) => ((v - d0) / (d1 - d0)) * w;
              const shows = rows.map(
                (r, i) =>
                  !narrow && (selectedKey ? selectedKey === r.key : i === 0),
              );
              const layouts = rows.map((r, i) =>
                stripLayout(r, i, rowH, x, narrow, ridge, shows[i]),
              );
              const holes = layouts.flatMap((l) => l.holes);
              return (
                <>
                  {ticks.map((t) => (
                    <VRule
                      key={t}
                      className="mbc-grid"
                      x={x(t)}
                      y0={-8}
                      y1={h}
                      holes={holes}
                    />
                  ))}
                  <AxisX
                    scale={x}
                    ticks={ticks}
                    y={h}
                    width={w}
                    format={fmt}
                    title={axisTitle}
                  />
                  {threshold && (
                    <g>
                      <VRule
                        className="mbc-threshold"
                        x={x(threshold.value)}
                        y0={-10}
                        y1={h}
                        holes={holes}
                      />
                      <text
                        className="mbc-label is-ember"
                        x={thresholdLabelX(
                          x(threshold.value),
                          threshold.label,
                          w,
                          margin,
                        )}
                        y={-16}
                      >
                        {threshold.label}
                      </text>
                    </g>
                  )}
                  {rows.map((r, i) => (
                    <StripRow
                      key={r.key}
                      row={r}
                      y0={i * rowH}
                      rowH={rowH}
                      x={x}
                      narrow={narrow}
                      labelW={labelW}
                      ridge={ridge}
                      layout={layouts[i]}
                      emph={!selectedKey || selectedKey === r.key}
                      hot={active === i}
                      threshold={threshold?.value}
                      onSelect={onSelect}
                      width={width}
                    />
                  ))}
                </>
              );
            }}
          </PlotSvg>
        );
      }}
    </ChartFrame>
  );
}

type StripRowProps = {
  row: DistRow;
  y0: number;
  rowH: number;
  x: (v: number) => number;
  narrow: boolean;
  labelW: number;
  ridge: boolean;
  layout: StripLayout;
  emph: boolean;
  hot: boolean;
  threshold?: number;
  onSelect?: (key: string) => void;
  width: number;
};

function StripRow({
  row,
  y0,
  rowH,
  x,
  narrow,
  labelW,
  ridge,
  layout,
  emph,
  hot,
  threshold,
  onSelect,
  width,
}: StripRowProps) {
  const { reduce } = useFrame();
  const { cy } = layout;
  const values = row.marks
    .map((m) => val(m.figure))
    .filter((v): v is number => v !== null);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const shape = policyStyle(row.policy).shape;
  const color = emph ? "var(--ink)" : "var(--series-off)";
  const below = (v: number | null) =>
    threshold !== undefined && v !== null && v < threshold;
  const maxShare = Math.max(1e-9, ...(row.bins ?? []).map((b) => b.share));
  const tr = { duration: reduce ? 0 : DUR_STATE, ease: EASE };

  return (
    <motion.g
      initial={false}
      animate={{ y: y0 }}
      transition={tr}
      onClick={() => onSelect?.(row.key)}
      style={{ cursor: onSelect ? "pointer" : undefined, color }}
    >
      <rect className="mbc-hit" x={-labelW} y={0} width={width} height={rowH} />
      {hot && (
        <rect
          className="mbc-rowhot"
          x={-labelW}
          y={2}
          width={width}
          height={rowH - 4}
        />
      )}
      <text
        className={`mbc-label${emph ? " is-strong" : " is-muted"}`}
        x={narrow ? 0 : -labelW}
        y={narrow ? 14 : cy}
        dy={narrow ? 0 : "0.34em"}
      >
        {row.label}
      </text>
      {ridge && row.bins && (
        <path
          className={emph ? "mbc-ridge" : "mbc-ridge is-recede"}
          d={
            row.bins.reduce((d, b, k) => {
              const top = cy - 6 - (b.share / maxShare) * (rowH - 34);
              return `${d}${k === 0 ? `M${x(b.x0)},${cy - 6}` : ""}V${top}H${x(b.x1)}`;
            }, "") + `V${cy - 6}Z`
          }
        />
      )}
      {values.length > 0 && (
        <line
          className={emph ? "mbc-strip" : "mbc-strip is-recede"}
          x1={x(lo)}
          x2={x(hi)}
          y1={cy}
          y2={cy}
        />
      )}
      {row.marks.map((m) => {
        const v = val(m.figure);
        if (v === null) return null;
        const f = m.figure;
        const ember = below(v);
        const isMedian = m.key === "median";
        const isMean = m.key === "mean";
        const labelText = m.label;
        const lx = x(v);
        const labelUp = layout.up.has(m.key);
        return (
          <g key={m.key} {...sourceAttrs(f)}>
            {f.lower !== undefined && f.upper !== undefined && (
              <rect
                className={ember ? "mbc-ci is-ember" : "mbc-ci"}
                x={x(f.lower)}
                y={cy - 6}
                width={Math.max(1, x(f.upper) - x(f.lower))}
                height={12}
                rx={2}
              />
            )}
            {isMedian ? (
              <g style={{ color: ember ? "var(--ember)" : color }}>
                <Marker shape={shape} x={lx} y={cy} size={10} />
              </g>
            ) : isMean ? (
              <line
                className={ember ? "mbc-mean is-ember" : "mbc-mean"}
                x1={lx}
                x2={lx}
                y1={cy - 9}
                y2={cy + 9}
              />
            ) : (
              <line
                className={
                  ember
                    ? "mbc-qtick is-ember"
                    : emph
                      ? "mbc-qtick"
                      : "mbc-qtick is-recede"
                }
                x1={lx}
                x2={lx}
                y1={cy - 6}
                y2={cy + 6}
              />
            )}
            {labelUp && (
              <text
                className={`mbc-annot${ember ? " is-ember" : ""}`}
                x={lx}
                y={cy - 14}
                textAnchor="middle"
              >
                {labelText}
              </text>
            )}
          </g>
        );
      })}
      {!narrow &&
        values.length > 0 &&
        (() => {
          // Always right of the strip: the right margin is reserved for the widest value.
          const med = medianText(row);
          if (!med) return null;
          return (
            <text
              className="mbc-value mb-figure is-muted"
              x={x(hi) + 10}
              y={cy}
              dy="0.34em"
              {...sourceAttrs(med.figure)}
            >
              {med.text}
            </text>
          );
        })()}
      {row.marks.every((m) => val(m.figure) === null) && (
        <text className="mbc-none-text" x={0} y={cy} dy="0.34em">
          {row.marks[0]?.figure.status === "not_applicable"
            ? "Not applicable"
            : "Not computed"}
        </text>
      )}
    </motion.g>
  );
}
