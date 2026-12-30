/*
  ChangeBars: signed changes from zero with their 95% intervals, one row per comparison.
  The bar runs from zero to the change; the whisker is the interval. A change in the
  unfavourable direction is ember, a favourable one bone. When the interval contains zero the
  bar is outlined and unfilled and the row says "not distinguishable": the two cases cannot be
  told apart.

  import { ChangeBars } from "../../charts";

  <ChangeBars
    title="Change in failure when Dealer A defaults"
    reading="A dealer default adds failures in every setting shown."
    rows={effects.map((e) => ({ key: e.key, label: e.setting.label, change: e.failureChange }))}
    worse="positive" axisTitle="Change in failure, percentage points" />

  Props
    title, reading, note, level   as ChartFrame
    rows          { key, label, change: Figure (pp, USD m or share; lower/upper), policy?, sublabel? }[]
    worse         "positive" | "negative": the unfavourable sign (more failure is "positive";
                  less headroom is "negative")
    axisTitle     words and unit of the axis
    selectedKey, onSelect

  At 375px the label sits above each bar and the value text under it. Gridlines and the zero
  rule stop short of every label, value and "Not computed", so no line crosses text.

  VRule and textHole (exported for the other charts): a vertical rule broken around text boxes.
  exactTick(format, k) (exported too): a tick format that never prints a tick rounded to a value
  it is not (3.25 never reads 3.3, 12.5 never 13). ticksAtLeast(lo, hi, count, min): linearTicks
  with finer steps until at least `min` ticks fall in the range, so no axis is left with one.
*/
import { motion } from "motion/react";
import type { KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import { sourceAttrs } from "../ui/Num";
import { AxisX, linearTicks } from "./Axis";
import { ChartFrame, PlotSvg, useFrame } from "./ChartFrame";
import { crossesZero } from "./Dumbbell";
import { stepKey, textWidth, useActive, wrapText } from "./interaction";
import { HSpan, PolicySwatch } from "./glyphs";
import { ChartNum, rangeText, valueText } from "./num";
import { signedScale } from "./scales";
import { DUR_STATE, EASE, numTick, pctTick } from "./theme";

export type ChangeRow = {
  key: string;
  label: string;
  change: Figure;
  policy?: string;
  sublabel?: string;
};

type ChangeBarsProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  rows: ChangeRow[];
  worse: "positive" | "negative";
  axisTitle: string;
  selectedKey?: string;
  onSelect?: (key: string) => void;
};

const valOf = (f: Figure) =>
  f.status === "computed" && f.value !== null ? f.value : null;

/** A box, in plot coordinates, that a vertical rule must not cross. */
export type Hole = { x0: number; x1: number; y0: number; y1: number };

/**
 * The box of one line of text set at baseline `y`, from `x0` to `x0 + width`, with room to spare
 * (the width is measured at weight 500; bold labels run a few percent wider).
 */
export function textHole(
  x0: number,
  width: number,
  y: number,
  size = 12,
): Hole {
  return {
    x0: x0 - 3,
    x1: x0 + width * 1.04 + 3,
    y0: y - size * 0.92,
    y1: y + size * 0.3,
  };
}

/**
 * A tick format that prints each tick as `format` does when that is exact, and otherwise with as
 * many decimals as the tick needs, so a gridline is never labelled with a rounded value (a 0.25
 * step reads 3.25, 3.5, 3.75, not 3.3, 3.5, 3.8). `k` is the factor `format` applies (100 for
 * shares written as percentages).
 */
export function exactTick(
  format: (v: number) => string,
  k = 1,
): (v: number) => string {
  return (v: number) => {
    const text = format(v);
    const target = v * k;
    const tol = 1e-9 * Math.max(1, Math.abs(target));
    const printed = Number(text.replace("−", "-").replace("+", ""));
    if (!Number.isFinite(printed) || Math.abs(printed - target) <= tol)
      return text;
    let digits = 0;
    while (
      digits < 6 &&
      Math.abs(Number(target.toFixed(digits)) - target) > tol
    )
      digits += 1;
    const t = target
      .toFixed(digits)
      .replace(/(\.\d*?)0+$/, "$1")
      .replace(/\.$/, "");
    return t.startsWith("-") ? `−${t.slice(1)}` : t;
  };
}

/**
 * Evenly spaced ticks over [lo, hi] as linearTicks gives them for `count` steps, asking for finer
 * steps (up to three more) while fewer than `min` ticks fall in the range: a wide step can
 * otherwise leave an axis with a single "0".
 */
export function ticksAtLeast(
  lo: number,
  hi: number,
  count: number,
  min = 3,
): number[] {
  let ticks = linearTicks(lo, hi, count);
  for (let k = count + 1; ticks.length < min && k <= count + 3; k += 1)
    ticks = linearTicks(lo, hi, k);
  return ticks;
}

/** A vertical rule at `x` from `y0` to `y1`, broken wherever it would cross one of `holes`. */
export function VRule({
  x,
  y0,
  y1,
  holes = [],
  className,
}: {
  x: number;
  y0: number;
  y1: number;
  holes?: Hole[];
  className: string;
}) {
  const cuts = holes
    .filter((b) => x >= b.x0 && x <= b.x1 && b.y1 > y0 && b.y0 < y1)
    .sort((a, b) => a.y0 - b.y0);
  const segs: [number, number][] = [];
  let at = y0;
  for (const c of cuts) {
    if (c.y0 > at) segs.push([at, c.y0]);
    at = Math.max(at, c.y1);
  }
  if (at < y1) segs.push([at, y1]);
  return (
    <>
      {segs
        .filter(([a, b]) => b - a >= 2)
        .map(([a, b]) => (
          <line key={a} className={className} x1={x} x2={x} y1={a} y2={b} />
        ))}
    </>
  );
}

const NOT_DIST = ", not distinguishable";

/** Where a row's words go, so the rules can stop short of them. */
type BarLayout = {
  cy: number;
  lines: string[];
  value: { x: number; anchor: "start" | "end"; text: string } | null;
  holes: Hole[];
};

function barLayout(
  r: ChangeRow,
  i: number,
  rowH: number,
  x: (v: number) => number,
  narrow: boolean,
  w: number,
): BarLayout {
  const v = valOf(r.change);
  const cy = narrow ? 46 : rowH / 2;
  const top = i * rowH;
  const holes: Hole[] = [];
  const lines = narrow
    ? wrapText(r.sublabel ? `${r.label} (${r.sublabel})` : r.label, w, 12, 2)
    : [];
  lines.forEach((line, k) =>
    holes.push(textHole(0, textWidth(line, 12), top + 14 + k * 15)),
  );
  let value: BarLayout["value"] = null;
  if (v === null) {
    const none =
      r.change.status === "not_applicable" ? "Not applicable" : "Not computed";
    holes.push(textHole(x(0) + 6, textWidth(none, 12), top + cy + 4));
  } else if (narrow) {
    const text =
      valueText(r.change, v) + (crossesZero(r.change) ? NOT_DIST : "");
    const tw = textWidth(text, 11.5, true);
    const fits = x(Math.min(0, v)) + tw <= w;
    const x0 = fits ? x(Math.min(0, v)) : w - tw;
    value = { x: fits ? x0 : w, anchor: fits ? "start" : "end", text };
    holes.push(textHole(x0, tw, top + cy + 21, 11.5));
  }
  return { cy, lines, value, holes };
}

export function ChangeBars({
  title,
  reading,
  note,
  level,
  rows,
  worse,
  axisTitle,
  selectedKey,
  onSelect,
}: ChangeBarsProps) {
  const [active, setActive] = useActive(rows.length);
  const row =
    rows[
      active ??
        Math.max(
          0,
          rows.findIndex((r) => r.key === selectedKey),
        )
    ];
  const isBad = (f: Figure) => {
    const v = valOf(f);
    if (v === null || crossesZero(f)) return false;
    return worse === "positive" ? v > 0 : v < 0;
  };
  const readout = row ? (
    <>
      <span className="mbc-readout__name">
        {row.policy && <PolicySwatch policy={row.policy} />}
        <strong>{row.label}</strong>
      </span>
      <span className={isBad(row.change) ? "is-ember" : undefined}>
        <ChartNum figure={row.change} />
      </span>
      {row.change.lower !== undefined && (
        <span {...sourceAttrs(row.change, "interval")}>
          95% interval {rangeText(row.change)}
        </span>
      )}
      {crossesZero(row.change) && (
        <span className="mbc-readout__hint">
          Not distinguishable from no change
        </span>
      )}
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

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      height={(w) => rows.length * (w < 560 ? 64 : 42) + 80}
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Comparison" },
          {
            key: "change",
            header: "Change with 95% interval",
            align: "right",
            num: { interval: true },
          },
        ],
        rows: rows.map((r) => ({
          label: r.sublabel ? `${r.label}, ${r.sublabel}` : r.label,
          change: r.change,
        })),
      }}
    >
      {({ width, readoutId }) => {
        const narrow = width < 560;
        const rowH = narrow ? 80 : 42;
        const labelW = narrow
          ? 0
          : Math.min(
              width * 0.4,
              Math.max(
                ...rows.map((r) =>
                  textWidth(
                    r.sublabel ? `${r.label} ${r.sublabel}` : r.label,
                    13,
                  ),
                ),
              ) + 30,
            );
        const margin = {
          top: 12,
          right: narrow ? 12 : 116,
          bottom: 52,
          left: labelW,
        };
        const height = rows.length * rowH + margin.top + margin.bottom;
        const vals = rows
          .flatMap((r) => [valOf(r.change), r.change.lower, r.change.upper])
          .filter((v): v is number => v !== null && v !== undefined);
        const plotW = width - margin.left - margin.right;
        const sc = signedScale(
          Math.min(0, ...vals),
          Math.max(0, ...vals),
          plotW,
        );
        const unit = rows[0]?.change.unit;
        const fmt =
          unit === "usd_m" || unit === "ratio"
            ? exactTick(numTick)
            : exactTick(pctTick, 100);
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
              const layouts = rows.map((r, i) =>
                barLayout(r, i, rowH, sc.x, narrow, w),
              );
              const holes = layouts.flatMap((l) => l.holes);
              return (
                <>
                  {sc.ticks.map((t) => (
                    <VRule
                      key={t}
                      className="mbc-grid"
                      x={sc.x(t)}
                      y0={0}
                      y1={h}
                      holes={holes}
                    />
                  ))}
                  <AxisX
                    scale={sc.x}
                    ticks={sc.ticks}
                    y={h}
                    width={w}
                    format={fmt}
                    title={axisTitle}
                  />
                  <VRule
                    className="mbc-baseline"
                    x={sc.x(0)}
                    y0={0}
                    y1={h}
                    holes={holes}
                  />
                  {rows.map((r, i) => (
                    <Bar
                      key={r.key}
                      r={r}
                      i={i}
                      rowH={rowH}
                      x={sc.x}
                      narrow={narrow}
                      labelW={labelW}
                      width={width}
                      w={w}
                      layout={layouts[i]}
                      emph={!selectedKey || selectedKey === r.key}
                      hot={active === i}
                      bad={isBad(r.change)}
                      onSelect={onSelect}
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

type BarProps = {
  r: ChangeRow;
  i: number;
  rowH: number;
  x: (v: number) => number;
  narrow: boolean;
  labelW: number;
  width: number;
  w: number;
  layout: BarLayout;
  emph: boolean;
  hot: boolean;
  bad: boolean;
  onSelect?: (key: string) => void;
};

function Bar({
  r,
  i,
  rowH,
  x,
  narrow,
  labelW,
  width,
  w,
  layout,
  emph,
  hot,
  bad,
  onSelect,
}: BarProps) {
  const { reduce } = useFrame();
  const tr = { duration: reduce ? 0 : DUR_STATE, ease: EASE };
  const v = valOf(r.change);
  const { cy } = layout;
  const open = crossesZero(r.change);
  const cls = open
    ? "mbc-bar is-open"
    : bad
      ? "mbc-bar is-ember"
      : emph
        ? "mbc-bar"
        : "mbc-bar is-recede";
  const text = v === null ? "" : valueText(r.change, v);
  return (
    <motion.g
      initial={false}
      animate={{ y: i * rowH }}
      transition={tr}
      style={{ cursor: onSelect ? "pointer" : undefined }}
      onClick={() => onSelect?.(r.key)}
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
      {narrow ? (
        <text
          className={`mbc-label mbc-halo${emph ? " is-strong" : " is-muted"}`}
          x={0}
          y={14}
        >
          {layout.lines.map((line, k) => (
            <tspan key={k} x={0} dy={k === 0 ? 0 : 15}>
              {line}
            </tspan>
          ))}
        </text>
      ) : (
        <text
          className={`mbc-label${emph ? " is-strong" : " is-muted"}`}
          x={-labelW}
          y={cy}
          dy="0.34em"
        >
          {r.label}
          {r.sublabel && <tspan className="mbc-sub"> {r.sublabel}</tspan>}
        </text>
      )}
      {v === null ? (
        <text className="mbc-none-text" x={x(0) + 6} y={cy} dy="0.34em">
          {r.change.status === "not_applicable"
            ? "Not applicable"
            : "Not computed"}
        </text>
      ) : (
        <g {...sourceAttrs(r.change)}>
          <motion.rect
            className={cls}
            x={0}
            y={cy - 6}
            width={1}
            height={12}
            vectorEffect="non-scaling-stroke"
            style={{ originX: 0 }}
            initial={false}
            animate={{
              x: Math.min(x(0), x(v)),
              scaleX: Math.max(1, Math.abs(x(v) - x(0))),
            }}
            transition={tr}
          />
          {r.change.lower !== undefined && r.change.upper !== undefined && (
            <Whisker lo={x(r.change.lower)} hi={x(r.change.upper)} barLo={Math.min(x(0), x(v))} barHi={Math.max(x(0), x(v))} filled={!open && emph} cy={cy} emph={emph} />
          )}
          {narrow && layout.value ? (
            <text
              className={`mbc-value mbc-halo mb-figure${bad ? " is-ember" : " is-muted"}`}
              x={layout.value.x}
              textAnchor={layout.value.anchor}
              y={cy + 21}
            >
              {layout.value.text}
            </text>
          ) : (
            <g>
              <text
                className={`mbc-value mb-figure${bad ? " is-ember" : " is-muted"}`}
                x={w + 12}
                y={cy}
                dy={open ? "-0.2em" : "0.34em"}
              >
                {text}
              </text>
              {open && (
                <text
                  className="mbc-annot"
                  x={w + 12}
                  y={cy + 13}
                  fontSize={11}
                >
                  not distinguishable
                </text>
              )}
            </g>
          )}
        </g>
      )}
    </motion.g>
  );
}

/**
 * The 95% interval of a bar. The part that lies over a filled bar is drawn in the ground
 * colour and the rest in ink, so the interval reads against the bar and the ground alike. A
 * receded bar is translucent, so its interval is drawn whole in the receded ink.
 */
function Whisker({ lo, hi, barLo, barHi, filled, cy, emph }: { lo: number; hi: number; barLo: number; barHi: number; filled: boolean; cy: number; emph: boolean }) {
  const base = emph ? "mbc-whisker" : "mbc-whisker is-recede";
  const knock = "mbc-whisker is-knock";
  const segs: { a: number; b: number; cls: string }[] = [];
  // The knocked stretch stops half a pixel inside the bar's ends so it never shows on the ground.
  const inLo = barLo + 0.5;
  const inHi = barHi - 0.5;
  if (!filled || inHi <= inLo || hi <= inLo || lo >= inHi) segs.push({ a: lo, b: hi, cls: base });
  else {
    if (lo < inLo) segs.push({ a: lo, b: inLo, cls: base });
    segs.push({ a: Math.max(lo, inLo), b: Math.min(hi, inHi), cls: knock });
    if (hi > inHi) segs.push({ a: inHi, b: hi, cls: base });
  }
  const inBar = (px: number) => filled && px >= barLo && px <= barHi;
  return (
    <>
      {segs.map((sg, k) => (
        <HSpan key={k} x0={sg.a} x1={sg.b} y={cy} className={sg.cls} />
      ))}
      {[lo, hi].map((px, k) => (
        <line key={`c${k}`} className={inBar(px) ? knock : base} x1={px} x2={px} y1={cy - 5} y2={cy + 5} />
      ))}
    </>
  );
}
