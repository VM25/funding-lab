/*
  Dumbbell: paired values on one axis, one row per case, joined by a rule, with the signed
  change written at the end. For gross against net terminal cash, with against without a
  dealer default, or a contract term against the reference.

    first value (a)    a bone ring, labelled with `aLabel` on the first row
    second value (b)   a filled mark, labelled with `bLabel`
    change             written at the row end, ember when it is the worse direction; an
                       interval that contains zero reads "not distinguishable"

  import { Dumbbell } from "../../charts";

  <Dumbbell
    title="Free cash on day 30, gross and net of new financing"
    reading="Net of borrowing taken on day 30, the buffers keep less than gross cash suggests."
    aLabel="Gross" bLabel="Net of day-30 financing"
    rows={terminal.map((t) => ({ key: t.policy.key, label: t.policy.label, policy: t.policy.key,
      a: t.terminal_free_cash, b: t.terminal_free_cash_net }))}
    axisTitle="Mean free cash on day 30, USD millions" selectedKey="buffer" />

  Props
    title, reading, note, level   as ChartFrame
    rows          { key, label, policy?, a: Figure, b: Figure, change?: Figure }[]; a and b share
                  one unit (USD m or share); `change` is the published difference (b less a),
                  shown only when given (no difference is computed on the page)
    aLabel, bLabel  plain words for the two values
    worse         "higher" | "lower": which direction of b against a is unfavourable, for
                  the ember emphasis of the change (default "lower")
    axisTitle     words and unit of the axis
    selectedKey, onSelect
    digits        optional decimals for the two values in the readout (as Num digits), so they
                  can match headline figures printed at one precision

  At 375px labels sit above each pair and the change text moves under the rule. Gridlines and
  the zero rule stop short of every label, value and "Not computed".
*/
import { motion } from "motion/react";
import type { KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import { sourceAttrs } from "../ui/Num";
import { AxisX } from "./Axis";
import { exactTick, textHole, VRule, type Hole } from "./ChangeBars";
import { ChartFrame, PlotSvg, useFrame } from "./ChartFrame";
import { stepKey, textWidth, useActive, wrapText } from "./interaction";
import { HSpan, Marker, PolicySwatch } from "./glyphs";
import { ChartNum, rangeText, valueText } from "./num";
import { shareScale, signedScale } from "./scales";
import { DUR_STATE, EASE, numTick, pctTick, policyStyle } from "./theme";

export type DumbbellRow = {
  key: string;
  label: string;
  policy?: string;
  a: Figure;
  b: Figure;
  change?: Figure;
};

type DumbbellProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  rows: DumbbellRow[];
  aLabel: string;
  bLabel: string;
  worse?: "higher" | "lower";
  axisTitle: string;
  selectedKey?: string;
  onSelect?: (key: string) => void;
  /** Decimals for the two readout values (as Num digits). */
  digits?: number;
};

const num = (f: Figure) =>
  f.status === "computed" && f.value !== null
    ? f.value
    : f.status === "no_failure_observed"
      ? 0
      : null;

export function crossesZero(f?: Figure): boolean {
  return (
    !!f &&
    f.lower !== undefined &&
    f.upper !== undefined &&
    f.lower <= 0 &&
    f.upper >= 0
  );
}

const noneText = (r: DumbbellRow) =>
  num(r.a) === null && r.a.status === "not_applicable"
    ? "Not applicable: no trial survives"
    : "Not computed";

const changeLine = (r: DumbbellRow) =>
  r.change && r.change.value !== null
    ? `${valueText(r.change, r.change.value)}${crossesZero(r.change) ? ", not distinguishable" : ""}`
    : "";

/** Where the change text goes under the rule at 375px. */
const narrowChangeX = (text: string, lo: number, w: number) =>
  Math.max(0, Math.min(lo, w - textWidth(text, 11.5, true)));

/** The boxes of a row's words, in plot coordinates, so the rules can stop short of them. */
function rowHoles(
  r: DumbbellRow,
  i: number,
  rowH: number,
  x: (v: number) => number,
  narrow: boolean,
  labelW: number,
  w: number,
  aLabel: string,
  bLabel: string,
): Hole[] {
  const top = i * rowH;
  const cy = narrow ? 34 : rowH / 2;
  const a = num(r.a);
  const b = num(r.b);
  const holes: Hole[] = [];
  if (narrow) holes.push(textHole(-labelW, textWidth(r.label, 12), top + 14));
  if (a === null || b === null) {
    holes.push(textHole(0, textWidth(noneText(r), 12), top + cy + 4));
    return holes;
  }
  if (i === 0 && !narrow) {
    const { left, right } = pairLegend(x(a), x(b), cy, w, aLabel, bLabel);
    holes.push(
      textHole(left.x, textWidth(left.text, 12), top + left.y),
      textHole(right.x, textWidth(right.text, 12), top + right.y),
    );
  }
  const ct = changeLine(r);
  if (narrow && ct)
    holes.push(
      textHole(
        narrowChangeX(ct, x(Math.min(a, b)), w),
        textWidth(ct, 11.5, true),
        top + cy + 20,
        11.5,
      ),
    );
  return holes;
}

export function Dumbbell({
  title,
  reading,
  note,
  level,
  rows,
  aLabel,
  bLabel,
  worse = "lower",
  axisTitle,
  selectedKey,
  onSelect,
  digits,
}: DumbbellProps) {
  const [active, setActive] = useActive(rows.length);
  const row =
    rows[
      active ??
        Math.max(
          0,
          rows.findIndex((r) => r.key === selectedKey),
        )
    ];
  const readout = row ? (
    <>
      <span className="mbc-readout__name">
        {row.policy && <PolicySwatch policy={row.policy} />}
        <strong>{row.label}</strong>
      </span>
      <span>
        {aLabel} <ChartNum figure={row.a} digits={digits} />
      </span>
      <span>
        {bLabel} <ChartNum figure={row.b} digits={digits} />
      </span>
      {row.change && (
        <span className={changeTone(row.change, worse)}>
          Change <ChartNum figure={row.change} />
          {row.change.lower !== undefined && (
            <span {...sourceAttrs(row.change, "interval")}>
              {" "}
              (95% interval {rangeText(row.change)})
            </span>
          )}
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
      height={(w) => rows.length * (w < 560 ? 66 : 46) + 90}
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Case" },
          { key: "a", header: aLabel, align: "right", num: { interval: true } },
          { key: "b", header: bLabel, align: "right", num: { interval: true } },
          ...(rows.some((r) => r.change)
            ? [
                {
                  key: "change",
                  header: "Change",
                  align: "right" as const,
                  num: { interval: true },
                },
              ]
            : []),
        ],
        rows: rows.map((r) => ({
          label: r.label,
          a: r.a,
          b: r.b,
          change: r.change ?? null,
        })),
      }}
    >
      {({ width, readoutId }) => {
        const narrow = width < 560;
        const rowH = narrow ? 66 : 46;
        // Narrow rows keep an 8px inset so a mark at the left end of the scale stays whole.
        const labelW = narrow
          ? 8
          : Math.min(
              220,
              Math.max(...rows.map((r) => textWidth(r.label, 13))) + 30,
            );
        const changeW = narrow || !rows.some((r) => r.change) ? 12 : 120;
        const margin = { top: 36, right: changeW, bottom: 52, left: labelW };
        const height = rows.length * rowH + margin.top + margin.bottom;
        const vals = rows
          .flatMap((r) => [r.a, r.b].flatMap((f) => [num(f), f.lower, f.upper]))
          .filter((v): v is number => v !== null && v !== undefined);
        const unit = rows[0]?.a.unit ?? "usd_m";
        const share = unit === "share" || unit === "rate";
        const plotW = width - margin.left - margin.right;
        const sc =
          share && Math.min(...vals) >= 0
            ? shareScale("linear", Math.max(...vals), plotW)
            : signedScale(Math.min(...vals), Math.max(...vals), plotW);
        const fmt = share ? exactTick(pctTick, 100) : exactTick(numTick);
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
              const holes = rows.flatMap((r, i) =>
                rowHoles(r, i, rowH, sc.x, narrow, labelW, w, aLabel, bLabel),
              );
              return (
                <>
                  {sc.ticks.map((t) => (
                    <VRule
                      key={t}
                      className="mbc-grid"
                      x={sc.x(t)}
                      y0={-8}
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
                  {sc.domain[0] < 0 && (
                    <VRule
                      className="mbc-baseline"
                      x={sc.x(0)}
                      y0={-8}
                      y1={h}
                      holes={holes}
                    />
                  )}
                  {rows.map((r, i) => (
                    <DumbbellRowMark
                      key={r.key}
                      r={r}
                      i={i}
                      rowH={rowH}
                      x={sc.x}
                      narrow={narrow}
                      labelW={labelW}
                      width={width}
                      w={w}
                      emph={!selectedKey || selectedKey === r.key}
                      hot={active === i}
                      first={i === 0}
                      aLabel={aLabel}
                      bLabel={bLabel}
                      worse={worse}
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

function changeTone(change: Figure, worse: "higher" | "lower") {
  if (crossesZero(change) || change.value === null) return undefined;
  const bad = worse === "lower" ? change.value < 0 : change.value > 0;
  return bad ? "is-ember" : undefined;
}

type MarkProps = {
  r: DumbbellRow;
  i: number;
  rowH: number;
  x: (v: number) => number;
  narrow: boolean;
  labelW: number;
  width: number;
  w: number;
  emph: boolean;
  hot: boolean;
  first: boolean;
  aLabel: string;
  bLabel: string;
  worse: "higher" | "lower";
  onSelect?: (key: string) => void;
};

function DumbbellRowMark({
  r,
  i,
  rowH,
  x,
  narrow,
  labelW,
  width,
  w,
  emph,
  hot,
  first,
  aLabel,
  bLabel,
  worse,
  onSelect,
}: MarkProps) {
  const { reduce } = useFrame();
  const tr = { duration: reduce ? 0 : DUR_STATE, ease: EASE };
  const a = num(r.a);
  const b = num(r.b);
  const cy = narrow ? 34 : rowH / 2;
  const color = emph ? "var(--ink)" : "var(--series-off)";
  const shape = policyStyle(r.policy).shape;
  const tone = r.change ? changeTone(r.change, worse) : undefined;
  const changeText = changeLine(r);
  return (
    <motion.g
      initial={false}
      animate={{ y: i * rowH }}
      transition={tr}
      style={{ color, cursor: onSelect ? "pointer" : undefined }}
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
          x={-labelW}
          y={14}
        >
          {r.label}
        </text>
      ) : (
        // A label longer than its column wraps instead of running into the axis.
        <text
          className={`mbc-label${emph ? " is-strong" : " is-muted"}`}
          x={-labelW}
          y={cy - (wrapText(r.label, labelW - 16, 13, 2).length - 1) * 8}
        >
          {wrapText(r.label, labelW - 16, 13, 2).map((line, k) => (
            <tspan key={k} x={-labelW} dy={k === 0 ? "0.34em" : 16}>
              {line}
            </tspan>
          ))}
        </text>
      )}
      {a === null || b === null ? (
        <text className="mbc-none-text" x={0} y={cy} dy="0.34em">
          {noneText(r)}
        </text>
      ) : (
        <>
          <HSpan
            x0={x(a)}
            x1={x(b)}
            y={cy}
            className={emph ? "mbc-dumb" : "mbc-dumb is-recede"}
          />
          <g {...sourceAttrs(r.a)}>
            <circle
              className={emph ? "mbc-ring" : "mbc-ring is-recede"}
              cx={x(a)}
              cy={cy}
              r={5}
            />
          </g>
          <g {...sourceAttrs(r.b)}>
            <Marker shape={shape} x={x(b)} y={cy} size={hot ? 11 : 9} />
          </g>
          {first && !narrow && (
            <PairLegend
              xa={x(a)}
              xb={x(b)}
              cy={cy}
              w={w}
              aLabel={aLabel}
              bLabel={bLabel}
            />
          )}
          {changeText &&
            (narrow ? (
              <text
                className={`mbc-value mbc-halo mb-figure${tone ? " is-ember" : " is-muted"}`}
                x={narrowChangeX(changeText, x(Math.min(a, b)), w)}
                y={cy + 20}
                {...sourceAttrs(r.change as Figure)}
              >
                {changeText}
              </text>
            ) : (
              <g>
                <text
                  className={`mbc-value mb-figure${tone ? " is-ember" : " is-muted"}`}
                  x={w + 14}
                  y={cy}
                  dy={crossesZero(r.change) ? "-0.2em" : "0.34em"}
                  {...sourceAttrs(r.change as Figure)}
                >
                  {r.change && r.change.value !== null
                    ? valueText(r.change, r.change.value)
                    : ""}
                </text>
                {crossesZero(r.change) && (
                  <text
                    className="mbc-annot"
                    x={w + 14}
                    y={cy + 13}
                    fontSize={11}
                  >
                    not distinguishable
                  </text>
                )}
              </g>
            ))}
        </>
      )}
    </motion.g>
  );
}

/**
 * The two direct labels over the first row. Each sits beside its own mark, outside the pair,
 * and is kept inside the plot; when the two would touch, the left one moves up a line.
 */
function PairLegend({
  xa,
  xb,
  cy,
  w,
  aLabel,
  bLabel,
}: {
  xa: number;
  xb: number;
  cy: number;
  w: number;
  aLabel: string;
  bLabel: string;
}) {
  const { left, right } = pairLegend(xa, xb, cy, w, aLabel, bLabel);
  return (
    <>
      <text className="mbc-annot mbc-halo" x={left.x} y={left.y}>
        {left.text}
      </text>
      <text className="mbc-annot mbc-halo" x={right.x} y={right.y}>
        {right.text}
      </text>
    </>
  );
}

function pairLegend(
  xa: number,
  xb: number,
  cy: number,
  w: number,
  aLabel: string,
  bLabel: string,
) {
  const wa = textWidth(aLabel, 12);
  const wb = textWidth(bLabel, 12);
  const aFirst = xa <= xb;
  const [lx, lw, rx, rw] = aFirst ? [xa, wa, xb, wb] : [xb, wb, xa, wa];
  const leftStart = Math.max(0, lx - lw);
  const rightStart = Math.max(leftStart, Math.min(rx, w - rw));
  const clash = leftStart + lw + 10 > rightStart;
  const leftY = clash ? cy - 29 : cy - 13;
  const left = { x: leftStart, y: leftY, text: aFirst ? aLabel : bLabel };
  const right = {
    x: clash ? Math.min(rightStart, w - rw) : rightStart,
    y: cy - 13,
    text: aFirst ? bLabel : aLabel,
  };
  return { left, right };
}
