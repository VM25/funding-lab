/*
  PathLines: one market path and the liquidity it leaves, through the 30 days, on a shared
  day axis. Short market panels on top (the equity index change, a rate), the liquidity panel
  below with one line per policy (line pattern, marker and direct label; the selected policy
  in full ink, the others receded). A missed payment ends a line in an ember marker at its
  day, with the shortfall below zero where the series carries it. One day cursor, driven from
  outside, crosses every panel; the readout gives the exact values of that day.

  import { PathLines } from "../../charts";

  <PathLines
    title="A 12% equity fall, day by day"
    reading="Waterfall sells early and keeps paying; never sells misses a margin call on day 7."
    market={[
      { key: "eq", label: "Equity index, change since day 0, %", series: replay.market.equityChange },
      { key: "r5", label: "Five-year rate, %", series: replay.market.fiveYearRate },
    ]}
    lines={replay.policies.map((p) => ({ key: p.key, label: p.label, policy: p.key, series: p.headroom,
      failureDay: p.outcome.failureDay }))}
    liquidityTitle="Headroom, USD millions"
    events={[{ day: 5, label: "Move begins" }]}
    selectedKey={policy} onSelect={setPolicy} day={day} onDayChange={setDay} />

  Props
    title, reading, note, level   as ChartFrame
    market          { key, label (title with unit), series: Series }[] (0 to 2 panels; shares and
                    rates are fractions)
    lines           { key, label, policy?, series: Series (USD millions, day 0 to horizon, null
                    after a failure), failureDay?: Figure | null }[]
    liquidityTitle  y title of the liquidity panel (default "Free cash, USD millions")
    events          { day, label }[] marked across every panel as a thin rule with words
    selectedKey, onSelect
    day, onDayChange   controlled day cursor; arrow keys and the pointer move it

  At 375px the market panels shrink to 64px with two ticks each, the end labels give way to the
  readout, and day ticks fall to every tenth day. Event rules and the day cursor stop short of
  each panel title. Tick labels print exactly (a quarter-point step reads 3.25, never 3.3).
*/
import { motion } from "motion/react";
import type { KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import type { Series } from "../data/stress";
import { formatDay } from "../ui/format";
import { sourceAttrs } from "../ui/Num";
import { AxisX, AxisY, dayTicks, yTickWidth } from "./Axis";
import { exactTick, textHole, ticksAtLeast, VRule } from "./ChangeBars";
import { ChartFrame, PlotSvg, useFrame } from "./ChartFrame";
import { Marker, PolicySwatch } from "./glyphs";
import { dodge, stepKey, textWidth, useActive } from "./interaction";
import { ChartNum } from "./num";
import { seriesExtent, seriesPath, seriesPoint } from "./series";
import { DUR_STATE, EASE, numTick, pctTick, policyStyle } from "./theme";

export type MarketPanel = { key: string; label: string; series: Series };
export type PathLine = {
  key: string;
  label: string;
  policy?: string;
  series: Series;
  failureDay?: Figure | null;
};

type PathLinesProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  market: MarketPanel[];
  lines: PathLine[];
  liquidityTitle?: string;
  events?: { day: number; label: string }[];
  selectedKey?: string;
  onSelect?: (key: string) => void;
  day?: number | null;
  onDayChange?: (day: number | null) => void;
};

const isShare = (s: Series) => s.unit === "share" || s.unit === "rate";

export function PathLines({
  title,
  reading,
  note,
  level,
  market,
  lines,
  liquidityTitle = "Free cash, USD millions",
  events = [],
  selectedKey,
  onSelect,
  day,
  onDayChange,
}: PathLinesProps) {
  const horizon = Math.max(
    1,
    ...lines.map((l) => l.series.values.length - 1),
    ...market.map((m) => m.series.values.length - 1),
  );
  const [active, setActive] = useActive(
    horizon + 1,
    day === undefined ? undefined : day,
    onDayChange,
  );
  const sel = lines.find((l) => l.key === selectedKey) ?? lines[0];

  const readout =
    active !== null ? (
      <>
        <strong>{formatDay(active)}</strong>
        {market.map((m) => (
          <span key={m.key}>
            {m.label.split(",")[0]}{" "}
            <ChartNum figure={seriesPoint(m.series, active)} />
          </span>
        ))}
        {lines.map((l) => {
          const failed =
            l.failureDay?.value !== null &&
            l.failureDay?.value !== undefined &&
            active >= l.failureDay.value;
          const point = seriesPoint(l.series, active);
          return (
            <span
              key={l.key}
              className={`mbc-readout__name${failed ? " is-ember" : ""}`}
            >
              {l.policy && (
                <PolicySwatch policy={l.policy} muted={l.key !== sel?.key} />
              )}
              {l.label}{" "}
              {failed && point.value === null && l.failureDay ? (
                <span {...sourceAttrs(l.failureDay)}>
                  missed a payment on {formatDay(l.failureDay.value as number)}
                </span>
              ) : (
                <ChartNum figure={point} />
              )}
            </span>
          );
        })}
      </>
    ) : (
      <span className="mbc-readout__hint">
        Arrow keys or the pointer step through the days.
      </span>
    );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    const next = stepKey(e, active, horizon + 1);
    if (next !== undefined) setActive(next);
  };

  const exactDays = [0, 5, 10, 15, 20, 25, 30].filter((d) => d <= horizon);

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      height={(w) =>
        (w < 560 ? 64 : 92) * market.length + (w < 560 ? 280 : 320)
      }
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Series" },
          ...exactDays.map((d) => ({
            key: `d${d}`,
            header: formatDay(d),
            align: "right" as const,
          })),
        ],
        rows: [
          ...market.map((m) => ({
            key: m.key,
            label: m.label,
            series: m.series,
          })),
          ...lines.map((l) => ({
            key: l.key,
            label: l.label,
            series: l.series,
          })),
        ].map((r) => {
          const row: Record<string, unknown> = { label: r.label };
          exactDays.forEach((d) => (row[`d${d}`] = seriesPoint(r.series, d)));
          return row as Record<string, never>;
        }),
      }}
    >
      {({ width, height, readoutId }) => (
        <PathPlot
          width={width}
          height={height}
          readoutId={readoutId}
          title={title}
          market={market}
          lines={lines}
          horizon={horizon}
          liquidityTitle={liquidityTitle}
          events={events}
          sel={sel?.key}
          active={active}
          setActive={setActive}
          onKeyDown={keyDown}
          onSelect={onSelect}
        />
      )}
    </ChartFrame>
  );
}

type PlotProps = {
  width: number;
  height: number;
  readoutId: string;
  title: string;
  market: MarketPanel[];
  lines: PathLine[];
  horizon: number;
  liquidityTitle: string;
  events: { day: number; label: string }[];
  sel?: string;
  active: number | null;
  setActive: (d: number | null) => void;
  onKeyDown: (e: KeyboardEvent<SVGSVGElement>) => void;
  onSelect?: (key: string) => void;
};

function PathPlot({
  width,
  height,
  readoutId,
  title,
  market,
  lines,
  horizon,
  liquidityTitle,
  events,
  sel,
  active,
  setActive,
  onKeyDown,
  onSelect,
}: PlotProps) {
  const { reduce } = useFrame();
  const narrow = width < 560;
  const panelH = narrow ? 64 : 92;
  const gap = 34;
  const [lo, hi] = seriesExtent(lines.map((l) => l.series));
  const yLo = Math.min(0, lo);
  const yHi = (hi <= yLo ? yLo + 1 : hi) + (hi - yLo || 1) * 0.04;
  const liqTicks = ticksAtLeast(yLo, yHi, narrow ? 3 : 4);
  // Each market panel spans its own padded range; ticks sit inside it, the line never leaves it.
  const marketDomains = market.map((m) => {
    const [a, b] = seriesExtent([m.series]);
    const pad = (b - a || Math.abs(a) || 0.01) * 0.12;
    return [a - pad, b + pad] as const;
  });
  const marketTicks = marketDomains.map(([a, b]) => ticksAtLeast(a, b, 3, 2));
  // Ticks print exactly: a quarter-point rate step reads 3.25, 3.5, 3.75.
  const fmtFor = (s: Series) =>
    isShare(s) ? exactTick(pctTick, 100) : exactTick(numTick);
  const liqFmt = exactTick(numTick);
  const leftW = Math.max(
    40,
    yTickWidth(liqTicks, liqFmt),
    ...market.map((m, i) => yTickWidth(marketTicks[i], fmtFor(m.series))),
  );
  const labelW = narrow
    ? 0
    : Math.max(...lines.map((l) => textWidth(l.label, 12))) + 22;
  const margin = {
    top: events.length ? 48 : 30,
    right: labelW + 8,
    bottom: 52,
    left: leftW,
  };
  const w = width - margin.left - margin.right;
  const x = (d: number) => (d / horizon) * w;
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
      onPointer={(px) =>
        setActive(
          Math.max(0, Math.min(horizon, Math.round((px / w) * horizon))),
        )
      }
      onLeave={() => setActive(null)}
    >
      {({ h }) => {
        const liqTop = market.length * (panelH + gap);
        const liqH = h - liqTop;
        const yLiq = (v: number) =>
          liqTop + liqH - ((v - yLo) / (yHi - yLo)) * liqH;
        const ends = lines.map((l) => {
          const last = [...l.series.values]
            .reverse()
            .find((v) => v !== null && v !== undefined);
          return yLiq(last ?? 0);
        });
        const labelYs = dodge(ends, 15, liqTop, liqTop + liqH);
        const ordered = [...lines].sort(
          (a, b) => (a.key === sel ? 1 : 0) - (b.key === sel ? 1 : 0),
        );
        // Panel titles (set 14px above each panel, from the figure's left edge) and event words:
        // the event rules and the day cursor break around them.
        const holes = [
          ...market.map((m, i) =>
            textHole(
              -margin.left,
              textWidth(m.label, 12),
              i * (panelH + gap) - 14,
            ),
          ),
          textHole(-margin.left, textWidth(liquidityTitle, 12), liqTop - 14),
          ...events.map((ev) =>
            textHole(x(ev.day) + 5, textWidth(ev.label, 12), -30),
          ),
        ];
        return (
          <>
            {market.map((m, i) => {
              const ticks = marketTicks[i];
              const [d0, d1] = marketDomains[i];
              const top = i * (panelH + gap);
              const y = (v: number) =>
                top + panelH - ((v - d0) / (d1 - d0)) * panelH;
              return (
                <g key={m.key}>
                  <g transform={`translate(0,${top})`}>
                    <AxisY
                      scale={(v) => y(v) - top}
                      ticks={ticks}
                      width={w}
                      format={fmtFor(m.series)}
                      title={m.label}
                      offset={margin.left}
                    />
                  </g>
                  <motion.path
                    className="mbc-line is-market"
                    initial={false}
                    animate={{ d: seriesPath(m.series.values, x, y) }}
                    transition={morph}
                  />
                </g>
              );
            })}
            <g transform={`translate(0,${liqTop})`}>
              <AxisY
                scale={(v) => yLiq(v) - liqTop}
                ticks={liqTicks}
                width={w}
                format={liqFmt}
                title={liquidityTitle}
                offset={margin.left}
              />
            </g>
            {yLo < 0 && (
              <line
                className="mbc-zero"
                x1={0}
                x2={w}
                y1={yLiq(0)}
                y2={yLiq(0)}
              />
            )}
            <AxisX
              scale={x}
              ticks={[0, ...dayTicks(horizon, w).filter((d) => d > 1)]}
              y={h}
              width={w}
              title="Business day"
            />
            {events.map((ev) => (
              <g key={`${ev.day}-${ev.label}`}>
                <VRule
                  className="mbc-event"
                  x={x(ev.day)}
                  y0={-26}
                  y1={h}
                  holes={holes}
                />
                <text className="mbc-annot" x={x(ev.day) + 5} y={-30}>
                  {ev.label}
                </text>
              </g>
            ))}
            {ordered.map((l) => {
              const i = lines.indexOf(l);
              const st = policyStyle(l.policy);
              const emph = !sel || l.key === sel;
              const fd = l.failureDay?.value;
              const failVal =
                fd !== null && fd !== undefined ? l.series.values[fd] : null;
              return (
                <g
                  key={l.key}
                  style={{ color: emph ? "var(--ink)" : "var(--series-off)" }}
                  onClick={() => onSelect?.(l.key)}
                >
                  <motion.path
                    className={`mbc-line${emph ? "" : " is-recede"}`}
                    initial={false}
                    animate={{ d: seriesPath(l.series.values, x, yLiq) }}
                    transition={morph}
                    strokeDasharray={st.dash === "none" ? undefined : st.dash}
                  />
                  {fd !== null && fd !== undefined && l.failureDay ? (
                    <g className="mbc-ember" {...sourceAttrs(l.failureDay)}>
                      <Marker
                        shape={st.shape}
                        x={x(fd)}
                        y={yLiq(failVal ?? 0)}
                        size={11}
                        fill="var(--ember)"
                        stroke="var(--ember)"
                      />
                    </g>
                  ) : (
                    active !== null &&
                    l.series.values[active] !== null &&
                    l.series.values[active] !== undefined && (
                      <Marker
                        shape={st.shape}
                        x={x(active)}
                        y={yLiq(l.series.values[active] as number)}
                        size={emph ? 9 : 7}
                      />
                    )
                  )}
                  {!narrow && (
                    <g>
                      <line
                        className="mbc-annot-line"
                        x1={w + 6}
                        x2={w + 14}
                        y1={ends[i]}
                        y2={labelYs[i]}
                      />
                      <text
                        className={`mbc-label${fd !== null && fd !== undefined ? " is-ember" : emph ? " is-strong" : " is-muted"}`}
                        x={w + 18}
                        y={labelYs[i]}
                        dy="0.34em"
                      >
                        {l.label}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
            {active !== null && (
              <VRule
                className="mbc-cursor"
                x={x(active)}
                y0={0}
                y1={h}
                holes={holes}
              />
            )}
          </>
        );
      }}
    </PlotSvg>
  );
}
