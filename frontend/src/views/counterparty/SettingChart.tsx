/*
  SettingChart (local variant): a figure that changes with the dependence setting, the setting on
  the horizontal axis in its published order and the figure on the vertical axis. Each series is
  told apart by dash, marker and a direct label at its right end, never by hue. Intervals are
  whiskers. The selected setting carries a quiet column; pointer and arrow keys move a readout
  with the exact values, Enter or a press selects that setting.

  The kit's IntervalCompare draws one figure per row; this chart needs several series across an
  ordered setting, so it is kept in the view and drawn on the kit's frame, axes and tokens.

  Props
    title, reading, note    as ChartFrame
    settings      { key, label }[] in axis order
    series        { key, label, short?, dash, marker, points: Record<settingKey, Figure> }[]
    yTitle        plain words and unit of the vertical axis
    tick          formatter for the vertical ticks (through ui/format.ts)
    digits        decimals for exact values in the readout
    reference     { value, label } horizontal rule, such as "No wrong-way effect" at 1
    intervalLabel words for the whiskers in the readout ("95% interval" by default)
    readoutInterval  show the interval in the readout (default true)
    selectedKey, onSelect   the selected setting
    exact         the Exact figures table
*/
import { motion } from "motion/react";
import { useState, type KeyboardEvent } from "react";
import type { Figure } from "../../data/core";
import { AxisX, AxisY, ChartFrame, Marker, PlotSvg, linearTicks, stepKey, textWidth, yTickWidth, type ExactTable, type MarkerShape } from "../../charts";
import { DUR_STATE, EASE } from "../../charts";
import { formatRange, sourceAttrs } from "../../ui";
import { Num } from "../../ui";
import { settingShort } from "./figures";

export type SettingSeries = {
  key: string;
  label: string;
  short?: string;
  dash: string;
  marker: MarkerShape;
  points: Record<string, Figure | undefined>;
};

type Props = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  settings: { key: string; label: string }[];
  series: SettingSeries[];
  yTitle: string;
  tick: (v: number) => string;
  digits?: number;
  reference?: { value: number; label: string };
  intervalLabel?: string;
  readoutInterval?: boolean;
  selectedKey?: string;
  onSelect?: (key: string) => void;
  exact: ExactTable;
};

const val = (f?: Figure) => (f && f.status === "computed" && f.value !== null ? f.value : null);

export function SettingChart({
  title,
  reading,
  note,
  level = 3,
  settings,
  series,
  yTitle,
  tick,
  digits = 2,
  reference,
  intervalLabel = "95% interval",
  readoutInterval = true,
  selectedKey,
  onSelect,
  exact,
}: Props) {
  const [active, setActive] = useState<number | null>(null);
  const selectedIndex = Math.max(0, settings.findIndex((s) => s.key === selectedKey));
  const shown = active ?? selectedIndex;
  const setting = settings[shown];

  const readout = setting ? (
    <>
      <strong>{setting.label}</strong>
      {series.map((s) => {
        const f = s.points[setting.key];
        return (
          <span key={s.key}>
            {s.label}{" "}
            {f ? <Num figure={f} digits={digits} /> : <span className="mb-n__none">Not computed</span>}
            {readoutInterval && f && f.lower !== undefined && f.upper !== undefined && (
              <span className="counterparty-chart__ci" {...sourceAttrs(f, "interval")}>
                {" "}
                ({intervalLabel} {formatRange(f.lower, f.upper, f.unit, { digits })})
              </span>
            )}
          </span>
        );
      })}
    </>
  ) : null;

  const all = series.flatMap((s) => Object.values(s.points).flatMap((f) => [val(f), f?.upper ?? null])).filter((v): v is number => v !== null);
  const top = Math.max(reference ? reference.value * 1.1 : 0, ...all) || 1;

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    if ((e.key === "Enter" || e.key === " ") && onSelect) {
      e.preventDefault();
      onSelect(settings[shown].key);
      return;
    }
    const next = stepKey(e, active ?? selectedIndex, settings.length);
    if (next !== undefined) setActive(next);
  };

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      height={(w) => (w < 420 ? 260 : 300)}
      exact={exact}
      className="counterparty-chart"
    >
      {({ width, height, readoutId }) => {
        const narrow = width < 420;
        const labelOf = (s: SettingSeries) => (narrow ? (s.short ?? s.label) : s.label);
        const ticks = linearTicks(0, top, narrow ? 3 : 4);
        const yMax = Math.max(top, ticks[ticks.length - 1] ?? top);
        const left = Math.max(yTickWidth(ticks, tick), 30);
        const right = Math.ceil(Math.max(...series.map((s) => textWidth(labelOf(s), 12)))) + 16;
        const margin = { top: 30, right, bottom: 44, left };
        const plotW = width - margin.left - margin.right;
        const plotH = height - margin.top - margin.bottom;
        const step = plotW / Math.max(1, settings.length - 1);
        const x = (i: number) => i * step;
        const y = (v: number) => plotH - (v / yMax) * plotH;

        // Direct labels at the right end, nudged apart so they never overlap.
        const ends = series.map((s) => {
          const last = [...settings].reverse().find((st) => val(s.points[st.key]) !== null);
          const v = last ? val(s.points[last.key]) : null;
          return v === null ? plotH : y(v);
        });
        const order = ends.map((e, i) => [e, i] as const).sort((a, b) => a[0] - b[0]);
        const placed: number[] = new Array(series.length).fill(0);
        let prev = -Infinity;
        for (const [e, i] of order) {
          const at = Math.max(e, prev + 15);
          placed[i] = at;
          prev = at;
        }

        // The words of the reference rule sit at whichever end and side of the rule is clear
        // of every series, so a line or marker never runs through them.
        const refY = reference ? y(reference.value) : 0;
        const refW = reference ? textWidth(reference.label, 12) : 0;
        const refSpots = reference
          ? [
              { end: false, above: true },
              { end: false, above: false },
              { end: true, above: true },
              { end: true, above: false },
            ].map((spot) => {
              const x0 = spot.end ? plotW - 4 - refW : 4;
              const x1 = x0 + refW;
              const top = spot.above ? refY - 20 : refY + 5;
              const bottom = spot.above ? refY - 3 : refY + 21;
              let clear = Infinity;
              for (const s of series) {
                const pts = settings
                  .map((st, i) => ({ px: x(i), v: val(s.points[st.key]) }))
                  .filter((p): p is { px: number; v: number } => p.v !== null)
                  .map((p) => ({ px: p.px, py: y(p.v) }));
                for (let k = 0; k < pts.length; k += 1) {
                  const a = pts[k];
                  const b = pts[k + 1] ?? a;
                  for (let t = 0; t <= 8; t += 1) {
                    const px = a.px + ((b.px - a.px) * t) / 8;
                    if (px < x0 - 8 || px > x1 + 8) continue;
                    const py = a.py + ((b.py - a.py) * t) / 8;
                    clear = Math.min(clear, py < top ? top - py : py > bottom ? py - bottom : -1);
                  }
                }
              }
              return { ...spot, x0, x1, clear };
            })
          : [];
        const refSpot = refSpots.find((spot) => spot.clear >= 5) ?? [...refSpots].sort((a, b) => b.clear - a.clear)[0];

        return (
          <PlotSvg
            width={width}
            height={height}
            margin={margin}
            label={`${title}. Left and right arrows move between dependence settings; Enter selects one.`}
            describedBy={readoutId}
            focusable
            onKeyDown={keyDown}
            onPointer={(px) => setActive(Math.max(0, Math.min(settings.length - 1, Math.round(px / step))))}
            onLeave={() => setActive(null)}
            onBlur={() => setActive(null)}
          >
            {() => (
              <>
                <motion.rect
                  className="counterparty-chart__column"
                  y={-8}
                  width={Math.min(28, step * 0.7)}
                  height={plotH + 8}
                  initial={false}
                  animate={{ x: x(selectedIndex) - Math.min(28, step * 0.7) / 2 }}
                  transition={{ duration: DUR_STATE, ease: EASE }}
                />
                <AxisY scale={y} ticks={ticks.filter((t) => t <= yMax)} width={plotW} format={tick} title={yTitle} offset={margin.left} />
                {reference && (
                  <g>
                    <line className="mbc-ref" x1={0} x2={plotW} y1={y(reference.value)} y2={y(reference.value)} />
                  </g>
                )}
                {active !== null && <line className="mbc-cursor" x1={x(active)} x2={x(active)} y1={0} y2={plotH} />}
                {series.map((s, si) => {
                  const pts = settings.map((st, i) => ({ i, f: s.points[st.key] })).filter((p) => val(p.f) !== null);
                  const d = pts.map((p, k) => `${k === 0 ? "M" : "L"}${x(p.i)},${y(val(p.f) as number)}`).join("");
                  return (
                    <g key={s.key}>
                      <path className="mbc-line counterparty-chart__line" d={d} strokeDasharray={s.dash === "none" ? undefined : s.dash} />
                      {pts.map((p) => {
                        const f = p.f as Figure;
                        const cx = x(p.i);
                        const hasCi = f.lower !== undefined && f.upper !== undefined && Math.abs(y(f.lower) - y(f.upper)) > 1.5;
                        return (
                          <g key={p.i} {...sourceAttrs(f)}>
                            {hasCi && (
                              <>
                                <line className="mbc-whisker" x1={cx} x2={cx} y1={y(f.lower as number)} y2={y(f.upper as number)} />
                                <line className="mbc-whisker" x1={cx - 4} x2={cx + 4} y1={y(f.lower as number)} y2={y(f.lower as number)} />
                                <line className="mbc-whisker" x1={cx - 4} x2={cx + 4} y1={y(f.upper as number)} y2={y(f.upper as number)} />
                              </>
                            )}
                            <Marker shape={s.marker} x={cx} y={y(f.value as number)} size={8} />
                          </g>
                        );
                      })}
                      <text className="mbc-label is-strong" x={plotW + 10} y={placed[si]} dy="0.32em">
                        {labelOf(s)}
                      </text>
                    </g>
                  );
                })}
                {reference && refSpot && (
                  <text
                    className="mbc-annot counterparty-chart__refword"
                    x={refSpot.end ? plotW - 4 : 4}
                    y={refSpot.above ? refY - 6 : refY + 16}
                    textAnchor={refSpot.end ? "end" : "start"}
                  >
                    {reference.label}
                  </text>
                )}
                <AxisX
                  scale={x}
                  ticks={settings.map((_, i) => i)}
                  y={plotH}
                  width={plotW}
                  format={(i) => settingShort(settings[i]?.label ?? "")}
                  title="Dependence setting"
                />
              </>
            )}
          </PlotSvg>
        );
      }}
    </ChartFrame>
  );
}
