/*
  SurvivalCurves: the share of trials still meeting every payment, day by day through the
  horizon, one step line per policy. Policies differ by line pattern and marker and are
  labelled at the line end; the selected one is drawn in full ink, the others recede.
  Interval bands are optional.

  Where only the share surviving the whole horizon is published (no day-by-day curve), pass
  `end` without `series`: the chart then marks each policy at the horizon with its 95% interval
  and draws the days before it as an outlined, unfilled region with the words "Not computed"
  and the reason from `notComputed.note`. Nothing between day 0 and the horizon is invented.

  import { SurvivalCurves } from "../../charts";

  <SurvivalCurves
    title="Trials still meeting every payment"
    reading="Never sells loses the most trials; the buffers keep almost all."
    horizon={30}
    rows={cells.map((c) => ({ key: c.policy.key, label: c.policy.label, policy: c.policy.key, end: c.survival.atHorizon }))}
    notComputed={stress.survivalCurve}
    selectedKey="buffer" onSelect={setPolicy} bands />

  Props
    title, reading, note, level  as ChartFrame
    horizon         business days (30)
    rows            { key, label, policy?, series?: Series (share surviving at each close, day 0
                    to horizon, optional lower/upper), end?: Figure (share surviving at the
                    horizon with interval) }[]
    notComputed     Figure with status not_computed explaining why no day-by-day curve exists
    selectedKey, onSelect
    bands           draw interval bands where the series has them (default true)
    day, onDayChange  controlled day cursor for the curve mode
    axisTitle       y-axis title with unit (default "Trials still meeting every payment, %")

  Direct labels sit right of the plot, clear of the frame and the gridlines. At 375px the curve
  labels give way to the readout (the horizon marks keep theirs), and the y axis keeps three
  ticks, printed with as many decimals as their step needs.
*/
import { motion } from "motion/react";
import type { KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import type { Series } from "../data/stress";
import { formatDay } from "../ui/format";
import { sourceAttrs } from "../ui/Num";
import { AxisX, AxisY, dayTicks, yTickWidth } from "./Axis";
import { ticksAtLeast } from "./ChangeBars";
import { ChartFrame, PlotSvg, useFrame } from "./ChartFrame";
import { figureGloss } from "./gloss";
import { dodge, stepKey, textWidth, useActive } from "./interaction";
import { Marker, PolicySwatch } from "./glyphs";
import { ChartNum, rangeText } from "./num";
import { bandPath, seriesExtent, seriesPath, seriesPoint } from "./series";
import { DUR_STATE, EASE, pctTick, policyStyle } from "./theme";

export type SurvivalRow = {
  key: string;
  label: string;
  policy?: string;
  series?: Series;
  end?: Figure;
};

type SurvivalCurvesProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  horizon: number;
  rows: SurvivalRow[];
  notComputed?: Figure;
  selectedKey?: string;
  onSelect?: (key: string) => void;
  bands?: boolean;
  day?: number | null;
  onDayChange?: (day: number | null) => void;
  /** y-axis title with its unit (default "Trials still meeting every payment, %"). */
  axisTitle?: string;
};

export function SurvivalCurves({
  title,
  reading,
  note,
  level,
  horizon,
  rows,
  notComputed,
  selectedKey,
  onSelect,
  bands = true,
  day,
  onDayChange,
  axisTitle = "Trials still meeting every payment, %",
}: SurvivalCurvesProps) {
  const curves = rows.some((r) => r.series);
  const count = curves ? horizon + 1 : rows.length;
  const [active, setActive] = useActive(
    count,
    day === undefined ? undefined : day,
    onDayChange,
  );
  const sel = rows.find((r) => r.key === selectedKey) ?? rows[0];

  const readout = curves ? (
    active !== null ? (
      <>
        <strong>{formatDay(active)}</strong>
        {rows.map((r) =>
          r.series ? (
            <span key={r.key} className="mbc-readout__name">
              {r.policy && (
                <PolicySwatch policy={r.policy} muted={r.key !== sel?.key} />
              )}
              {r.label} <ChartNum figure={seriesPoint(r.series, active)} />
            </span>
          ) : null,
        )}
      </>
    ) : (
      <span className="mbc-readout__hint">
        Arrow keys or the pointer step through the days.
      </span>
    )
  ) : (
    (() => {
      const r = active !== null ? rows[active] : sel;
      if (!r?.end) return null;
      const g = figureGloss({
        ...r.end,
        value: r.end.value !== null ? 1 - r.end.value : null,
        lower: undefined,
        upper: undefined,
      });
      return (
        <>
          <span className="mbc-readout__name">
            {r.policy && <PolicySwatch policy={r.policy} />}
            <strong>{r.label}</strong>
          </span>
          <span>
            Still paying at day {horizon}: <ChartNum figure={r.end} />
          </span>
          {r.end.lower !== undefined && (
            <span {...sourceAttrs(r.end, "interval")}>
              95% interval {rangeText(r.end)}
            </span>
          )}
          {g && r.end.status === "computed" && (
            <span {...sourceAttrs(r.end, "gloss")}>failed in {g}</span>
          )}
        </>
      );
    })()
  );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    if (
      (e.key === "Enter" || e.key === " ") &&
      onSelect &&
      !curves &&
      active !== null
    ) {
      e.preventDefault();
      onSelect(rows[active].key);
      return;
    }
    const next = stepKey(e, active, count);
    if (next !== undefined) setActive(next);
  };

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      height={(w) => (w < 560 ? 320 : 380)}
      exact={{
        caption: title,
        columns: curves
          ? [
              { key: "label", header: "Policy" },
              ...[0, 5, 10, 15, 20, 25, 30]
                .filter((d) => d <= horizon)
                .map((d) => ({
                  key: `d${d}`,
                  header: formatDay(d),
                  align: "right" as const,
                })),
            ]
          : [
              { key: "label", header: "Policy" },
              {
                key: "end",
                header: `Still paying at day ${horizon}`,
                align: "right",
                num: { interval: true },
              },
            ],
        rows: rows.map((r) => {
          const row: Record<string, unknown> = { label: r.label };
          if (curves && r.series)
            [0, 5, 10, 15, 20, 25, 30].forEach(
              (d) => (row[`d${d}`] = seriesPoint(r.series as Series, d)),
            );
          else row.end = r.end ?? null;
          return row as Record<string, Figure | string | null>;
        }),
      }}
    >
      {({ width, height, readoutId }) => (
        <SurvivalPlot
          width={width}
          height={height}
          readoutId={readoutId}
          title={title}
          rows={rows}
          horizon={horizon}
          curves={curves}
          notComputed={notComputed}
          sel={sel?.key}
          bands={bands}
          active={active}
          setActive={setActive}
          onKeyDown={keyDown}
          onSelect={onSelect}
          axisTitle={axisTitle}
        />
      )}
    </ChartFrame>
  );
}

/**
 * Tick labels in percent with as many decimals as the step needs, so neighbouring ticks never
 * print alike (99, 99.5, 100 on a one-point scale); whole-point steps read as pctTick does.
 */
function tickFormat(ticks: number[]): (v: number) => string {
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) * 100 : 1;
  let digits = 0;
  while (
    digits < 4 &&
    Math.abs(Math.round(step * 10 ** digits) - step * 10 ** digits) > 1e-6
  )
    digits += 1;
  if (digits === 0) return pctTick;
  return (v: number) => {
    const t = (v * 100).toFixed(digits);
    return t.includes(".") ? t.replace(/0+$/, "").replace(/\.$/, "") : t;
  };
}

type PlotProps = {
  width: number;
  height: number;
  readoutId: string;
  title: string;
  rows: SurvivalRow[];
  horizon: number;
  curves: boolean;
  notComputed?: Figure;
  sel?: string;
  bands: boolean;
  active: number | null;
  setActive: (i: number | null) => void;
  onKeyDown: (e: KeyboardEvent<SVGSVGElement>) => void;
  onSelect?: (key: string) => void;
  axisTitle: string;
};

function SurvivalPlot({
  width,
  height,
  readoutId,
  title,
  rows,
  horizon,
  curves,
  notComputed,
  sel,
  bands,
  active,
  setActive,
  onKeyDown,
  onSelect,
  axisTitle,
}: PlotProps) {
  const { reduce } = useFrame();
  const narrow = width < 560;
  const [lo] = curves
    ? seriesExtent(rows.map((r) => r.series))
    : [
        Math.min(
          ...rows.map((r) => (r.end ? (r.end.lower ?? r.end.value ?? 1) : 1)),
        ),
      ];
  const yLo = Math.max(
    0,
    Math.floor((lo - Math.max(0.002, (1 - lo) * 0.12)) * 100) / 100,
  );
  const yTicks = ticksAtLeast(yLo, 1, narrow ? 3 : 4);
  const yFmt = tickFormat(yTicks);
  // Direct labels sit right of the plot, clear of the frame and the gridlines. The curves give
  // way to the readout at 375px; the horizon marks keep their labels, as nothing else names them.
  const labelled = !curves || !narrow;
  const labelW = labelled
    ? Math.max(...rows.map((r) => textWidth(r.label, 12))) + 22
    : 0;
  const margin = {
    top: 30,
    right: (labelled ? labelW : 12) + 8,
    bottom: 52,
    left: Math.max(40, yTickWidth(yTicks, yFmt)),
  };
  const w = width - margin.left - margin.right;
  const h = height - margin.top - margin.bottom;
  const x = (d: number) => (d / horizon) * w;
  const y = (v: number) => h - ((v - yLo) / (1 - yLo)) * h;
  const morph = { duration: reduce ? 0 : DUR_STATE, ease: EASE };

  const ends = rows.map((r) => {
    const val = r.series
      ? [...r.series.values]
          .reverse()
          .find((v) => v !== null && v !== undefined)
      : r.end?.value;
    return y(val ?? 1);
  });
  const labelYs = dodge(ends, 15, 0, h);
  const gridYs = yTicks.map(y);
  const ordered = [...rows].sort(
    (a, b) => (a.key === sel ? 1 : 0) - (b.key === sel ? 1 : 0),
  );

  return (
    <PlotSvg
      width={width}
      height={height}
      margin={margin}
      label={`${title}. ${curves ? "Left and right arrows move between days." : "Arrow keys move between policies."}`}
      describedBy={readoutId}
      focusable
      onKeyDown={onKeyDown}
      onPointer={(px, py) => {
        if (curves) setActive(Math.round((px / w) * horizon));
        else {
          let best = 0;
          let dist = Infinity;
          rows.forEach((_row, i) => {
            const d = Math.abs(ends[i] - py);
            if (d < dist) {
              dist = d;
              best = i;
            }
          });
          setActive(best);
        }
      }}
      onLeave={() => setActive(null)}
    >
      {() => (
        <>
          <AxisY
            scale={y}
            ticks={yTicks}
            width={w}
            format={yFmt}
            title={axisTitle}
            offset={margin.left}
          />
          <AxisX
            scale={x}
            ticks={[0, ...dayTicks(horizon, w).filter((d) => d > 1)]}
            y={h}
            width={w}
            title="Business day"
          />
          {!curves && (
            <g>
              <rect
                className="mbc-none-box"
                x={x(0) + 2}
                y={2}
                width={Math.max(0, x(horizon) - 26)}
                height={h - 4}
                rx={6}
              />
              {(() => {
                // The words sit at whichever height keeps them farthest from the gridlines.
                const top = -12;
                const bottom = narrow ? 41 : 25;
                const clearance = (at: number) =>
                  Math.min(
                    ...gridYs.map((g) =>
                      g < at + top
                        ? at + top - g
                        : g > at + bottom
                          ? g - at - bottom
                          : 0,
                    ),
                  );
                const spots = [h - 44 - (narrow ? 16 : 0), h / 2 - 10, 22];
                const best = spots.reduce((a, b) =>
                  clearance(b) > clearance(a) ? b : a,
                );
                // The figure's tag sits on the group, so it covers the words "Not computed"
                // and the sentence that explains them.
                return (
                  <g {...(notComputed ? sourceAttrs(notComputed) : {})}>
                    <text className="mbc-none-text mbc-halo" x={16} y={best}>
                      Not computed
                    </text>
                    <text className="mbc-annot mbc-halo" x={16} y={best + 20}>
                      {narrow
                        ? "Day-by-day shares"
                        : "Day-by-day shares are not published"}
                    </text>
                    {narrow && (
                      <text className="mbc-annot mbc-halo" x={16} y={best + 36}>
                        are not published
                      </text>
                    )}
                  </g>
                );
              })()}
            </g>
          )}
          {ordered.map((r) => {
            const i = rows.indexOf(r);
            const style = policyStyle(r.policy);
            const emph = !sel || r.key === sel;
            const cls = `mbc-line${emph ? "" : " is-recede"}`;
            const color = emph ? "var(--ink)" : "var(--series-off)";
            return (
              <g
                key={r.key}
                style={{ color }}
                onClick={() => onSelect?.(r.key)}
              >
                {r.series && bands && r.series.lower && r.series.upper && (
                  <motion.path
                    className="mbc-band"
                    initial={false}
                    animate={{
                      d: bandPath(r.series.lower, r.series.upper, x, y, true),
                    }}
                    transition={morph}
                    opacity={emph ? 1 : 0.5}
                  />
                )}
                {r.series && (
                  <motion.path
                    className={cls}
                    initial={false}
                    animate={{ d: seriesPath(r.series.values, x, y, true) }}
                    transition={morph}
                    strokeDasharray={
                      style.dash === "none" ? undefined : style.dash
                    }
                  />
                )}
                {!r.series && r.end && r.end.value !== null && (
                  <g {...sourceAttrs(r.end)}>
                    {r.end.lower !== undefined && r.end.upper !== undefined && (
                      <line
                        className={`mbc-interval${emph ? "" : " is-recede"}`}
                        x1={x(horizon)}
                        x2={x(horizon)}
                        y1={y(r.end.lower)}
                        y2={y(r.end.upper)}
                      />
                    )}
                    <Marker
                      shape={style.shape}
                      x={x(horizon)}
                      y={y(r.end.value)}
                      size={active === i ? 11 : 9}
                    />
                  </g>
                )}
                {labelled && (
                  <g>
                    <line
                      className="mbc-annot-line"
                      x1={x(horizon) + (curves ? 6 : 8)}
                      x2={x(horizon) + 14}
                      y1={ends[i]}
                      y2={labelYs[i]}
                    />
                    <text
                      className={`mbc-label${emph ? " is-strong" : " is-muted"}`}
                      x={x(horizon) + 18}
                      y={labelYs[i]}
                      dy="0.34em"
                    >
                      {r.label}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
          {curves && active !== null && (
            <line
              className="mbc-cursor"
              x1={x(active)}
              x2={x(active)}
              y1={0}
              y2={h}
            />
          )}
        </>
      )}
    </PlotSvg>
  );
}
