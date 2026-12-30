/*
  ExposureFan: what the fund would lose if a dealer defaulted, day by day over the horizon.
  A central line for expected exposure, a fan to the level exceeded in 1 in 20 trials and a
  fainter one to the level exceeded in 1 in 100 trials; the 95% interval of each of those
  estimates is drawn as a thin band along its edge. All bone: exposure is not cash and not a
  failure. The mirrored variant keeps two dealers apart: the first above a shared zero line,
  the second below it, on the same scale.

  import { ExposureFan } from "../../charts";

  <ExposureFan
    title="Exposure to each dealer"
    reading="Exposure builds in the first days and then holds near a plateau."
    profiles={[
      { key: "dealer_a", label: "Dealer A", expected: a.expected, p95: a.pfe.q95, p99: a.pfe.q99 },
      { key: "dealer_b", label: "Dealer B", expected: b.expected, p95: b.pfe.q95, p99: b.pfe.q99 },
    ]}
    mirrored day={day} onDayChange={setDay} />

  Props
    title, reading, note, level   as ChartFrame
    profiles      { key, label, expected: Series, p95?: Series, p99?: Series }[] (USD millions,
                  day 0 to horizon; p95 and p99 may carry lower/upper per day). One profile, or
                  two with `mirrored`.
    mirrored      draw the second profile below the zero line (default false)
    axisTitle     y title with unit (default "Exposure, USD millions")
    day, onDayChange   controlled day cursor; arrow keys and the pointer move it

  At 375px the fan keeps three y ticks, the edge labels move into the readout, and day ticks
  fall to every tenth day.
*/
import { motion } from "motion/react";
import type { KeyboardEvent } from "react";
import type { Series } from "../data/stress";
import { formatDay } from "../ui/format";
import { AxisX, AxisY, dayTicks, linearTicks, yTickWidth } from "./Axis";
import { ChartFrame, PlotSvg, useFrame } from "./ChartFrame";
import { stepKey, useActive } from "./interaction";
import { ChartNum } from "./num";
import { bandPath, seriesExtent, seriesPath, seriesPoint } from "./series";
import { DUR_STATE, EASE, niceCeil, numTick } from "./theme";

export type ExposureProfileRow = { key: string; label: string; expected: Series; p95?: Series; p99?: Series };

type ExposureFanProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  profiles: ExposureProfileRow[];
  mirrored?: boolean;
  axisTitle?: string;
  day?: number | null;
  onDayChange?: (day: number | null) => void;
};

const EDGE = { p95: "Exceeded in 1 in 20 trials", p99: "Exceeded in 1 in 100 trials" };

export function ExposureFan({ title, reading, note, level, profiles, mirrored = false, axisTitle = "Exposure, USD millions", day, onDayChange }: ExposureFanProps) {
  const shown = mirrored ? profiles.slice(0, 2) : profiles.slice(0, 1);
  const horizon = Math.max(1, ...shown.map((p) => p.expected.values.length - 1));
  const [active, setActive] = useActive(horizon + 1, day === undefined ? undefined : day, onDayChange);
  const at = active ?? horizon;

  const readout = (
    <>
      <strong>{active === null ? `${formatDay(horizon)}, end of horizon` : formatDay(active)}</strong>
      {shown.flatMap((p) => [
        ...(shown.length > 1 ? [<span key={`${p.key}-n`} className="mbc-readout__who">{p.label}</span>] : []),
        <span key={`${p.key}-e`}>
          Expected <ChartNum figure={seriesPoint(p.expected, at)} />
        </span>,
        ...(p.p95
          ? [
              <span key={`${p.key}-95`}>
                1 in 20 <ChartNum figure={seriesPoint(p.p95, at)} />
              </span>,
            ]
          : []),
        ...(p.p99
          ? [
              <span key={`${p.key}-99`}>
                1 in 100 <ChartNum figure={seriesPoint(p.p99, at)} />
              </span>,
            ]
          : []),
      ])}
    </>
  );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    const next = stepKey(e, active, horizon + 1, { start: horizon });
    if (next !== undefined) setActive(next);
  };

  const exactDays = [0, 1, 2, 5, 10, 15, 20, 25, 30].filter((d) => d <= horizon);

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      height={(w) => (mirrored ? (w < 560 ? 400 : 460) : w < 560 ? 300 : 360)}
      exact={{
        caption: title,
        columns: [
          { key: "day", header: "Business day" },
          ...shown.flatMap((p) => [
            { key: `${p.key}-e`, header: `${shown.length > 1 ? `${p.label}, ` : ""}expected`, align: "right" as const },
            ...(p.p95 ? [{ key: `${p.key}-95`, header: `${shown.length > 1 ? `${p.label}, ` : ""}1 in 20`, align: "right" as const, num: { interval: true } }] : []),
            ...(p.p99 ? [{ key: `${p.key}-99`, header: `${shown.length > 1 ? `${p.label}, ` : ""}1 in 100`, align: "right" as const, num: { interval: true } }] : []),
          ]),
        ],
        rows: exactDays.map((d) => {
          const row: Record<string, unknown> = { day: formatDay(d) };
          shown.forEach((p) => {
            row[`${p.key}-e`] = seriesPoint(p.expected, d);
            if (p.p95) row[`${p.key}-95`] = seriesPoint(p.p95, d);
            if (p.p99) row[`${p.key}-99`] = seriesPoint(p.p99, d);
          });
          return row as Record<string, never>;
        }),
      }}
    >
      {({ width, height, readoutId }) => (
        <FanPlot
          width={width}
          height={height}
          readoutId={readoutId}
          title={title}
          profiles={shown}
          mirrored={mirrored && shown.length > 1}
          horizon={horizon}
          axisTitle={axisTitle}
          active={active}
          setActive={setActive}
          onKeyDown={keyDown}
        />
      )}
    </ChartFrame>
  );
}

type FanPlotProps = {
  width: number;
  height: number;
  readoutId: string;
  title: string;
  profiles: ExposureProfileRow[];
  mirrored: boolean;
  horizon: number;
  axisTitle: string;
  active: number | null;
  setActive: (d: number | null) => void;
  onKeyDown: (e: KeyboardEvent<SVGSVGElement>) => void;
};

function FanPlot({ width, height, readoutId, title, profiles, mirrored, horizon, axisTitle, active, setActive, onKeyDown }: FanPlotProps) {
  const { reduce } = useFrame();
  const narrow = width < 560;
  const [, hiRaw] = seriesExtent(profiles.flatMap((p) => [p.expected, p.p95, p.p99]));
  const max = niceCeil(Math.max(hiRaw, 0.01));
  const ticksUp = linearTicks(0, max, narrow ? 2 : 4);
  const yTicks = mirrored ? [...ticksUp.slice(1).map((t) => -t).reverse(), ...ticksUp] : ticksUp;
  const fmt = (v: number) => numTick(Math.abs(v));
  const labelW = narrow ? 0 : 172;
  const margin = { top: 30, right: labelW + 10, bottom: 52, left: Math.max(40, yTickWidth(yTicks, fmt)) };
  const w = width - margin.left - margin.right;
  const h = height - margin.top - margin.bottom;
  const x = (d: number) => (d / horizon) * w;
  const span = mirrored ? h / 2 : h;
  const morph = { duration: reduce ? 0 : DUR_STATE, ease: EASE };

  return (
    <PlotSvg
      width={width}
      height={height}
      margin={margin}
      label={`${title}. Left and right arrows move between days.`}
      describedBy={readoutId}
      focusable
      onKeyDown={onKeyDown}
      onPointer={(px) => setActive(Math.max(0, Math.min(horizon, Math.round((px / w) * horizon))))}
      onLeave={() => setActive(null)}
    >
      {() => {
        const yFor = (sign: 1 | -1) => (v: number) => (mirrored ? span - sign * (v / max) * span : h - (v / max) * h);
        const yAxis = (v: number) => (mirrored ? span - (v / max) * span : h - (v / max) * h);
        return (
          <>
            <AxisY scale={yAxis} ticks={yTicks} width={w} format={fmt} title={axisTitle} offset={margin.left} />
            <AxisX scale={x} ticks={[0, ...dayTicks(horizon, w).filter((d) => d > 1)]} y={h} width={w} title="Business day" />
            {mirrored && <line className="mbc-zero" x1={0} x2={w} y1={span} y2={span} />}
            {profiles.map((p, i) => {
              const sign: 1 | -1 = mirrored && i === 1 ? -1 : 1;
              const y = yFor(sign);
              const zero = y(0);
              const base = p.expected.values.map((v) => (v === null ? null : 0));
              const end = (s?: Series) => {
                if (!s) return null;
                const v = [...s.values].reverse().find((n) => n !== null && n !== undefined);
                return v === undefined || v === null ? null : y(v);
              };
              return (
                <g key={p.key}>
                  {p.p99 && <motion.path className="mbc-fan is-outer" initial={false} animate={{ d: bandPath(base, p.p99.values, x, y) }} transition={morph} />}
                  {p.p95 && <motion.path className="mbc-fan" initial={false} animate={{ d: bandPath(base, p.p95.values, x, y) }} transition={morph} />}
                  {[p.p95, p.p99].map((s, k) =>
                    s && s.lower && s.upper ? (
                      <motion.path key={k} className="mbc-fan-ci" initial={false} animate={{ d: bandPath(s.lower, s.upper, x, y) }} transition={morph} />
                    ) : null,
                  )}
                  {p.p99 && <motion.path className="mbc-fan-edge is-outer" initial={false} animate={{ d: seriesPath(p.p99.values, x, y) }} transition={morph} />}
                  {p.p95 && <motion.path className="mbc-fan-edge" initial={false} animate={{ d: seriesPath(p.p95.values, x, y) }} transition={morph} />}
                  <motion.path className="mbc-line" initial={false} animate={{ d: seriesPath(p.expected.values, x, y) }} transition={morph} />
                  {mirrored && (
                    <text className="mbc-label is-strong" x={8} y={sign === 1 ? 14 : h - 10}>
                      {p.label}
                    </text>
                  )}
                  {!narrow && (
                    <g className="mbc-fan-labels">
                      {[
                        { text: "Expected", y: end(p.expected), strong: true },
                        { text: EDGE.p95, y: end(p.p95), strong: false },
                        { text: EDGE.p99, y: end(p.p99), strong: false },
                      ]
                        .filter((l) => l.y !== null)
                        .map((l, k, all) => {
                          // Keep the three edge labels at least 14px apart, in order away from zero.
                          const ys = all.map((a) => a.y as number);
                          let ly = ys[k];
                          for (let j = 1; j <= k; j += 1) ly = sign === 1 ? Math.min(ly, ys[j - 1] - 14 * (k - j + 1)) : Math.max(ly, ys[j - 1] + 14 * (k - j + 1));
                          return (
                            <text key={l.text} className={`mbc-label${l.strong ? " is-strong" : " is-muted"}`} x={w + 10} y={ly} dy="0.34em">
                              {l.text}
                            </text>
                          );
                        })}
                    </g>
                  )}
                  <line className="mbc-baseline" x1={0} x2={w} y1={zero} y2={zero} />
                </g>
              );
            })}
            {active !== null && <line className="mbc-cursor" x1={x(active)} x2={x(active)} y1={0} y2={h} />}
          </>
        );
      }}
    </PlotSvg>
  );
}
