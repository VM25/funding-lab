/*
  Runway: free cash day by day (the landing hero's chart, generalised). Free cash is a stepped
  liquid line over a faint liquid ground. Obligations falling due are ticks in a lane under the
  axis, one per obligation, longer for larger amounts. A missed payment is drawn where it
  happens: the amount due as an ember rule, the cash on hand as a liquid dot and the shortfall
  between them hatched in ember. A day cursor, driven from outside or by pointer and arrow keys,
  gives the exact figures of that day in the readout.

  import { Runway } from "../../charts";

  <Runway
    title="Free cash by business day"
    reading="Severe funding, Never sells: the overnight repo repayment on day 10 cannot be met."
    horizon={30}
    days={ledger.days.map((d) => ({ day: d.day, cash: d.free_cash }))}
    opening={openingCash}
    obligations={[{ key, day, amount, label: "Variation margin", party: "Dealer B", status: "failed" }]}
    failure={{ day: 10, due, cash, unmet, label: "Overnight repo repayment" }}
    events={[{ day: 5, label: "Funding tightens" }]}
    day={day} onDayChange={setDay} />

  Props
    title, reading, note, level     as ChartFrame
    horizon         business days modelled (30)
    days            { day, cash: Figure }[] (USD m), up to the failure day or the horizon
    opening         optional Figure of free cash at the opening close (day 0)
    obligations     { key, day, amount: Figure, label, party?, status? }[]; status "failed"
                    draws the tick in ember; "unpaid", "discharged" and others are named in the
                    readout as given in statusLabel
    failure         { day, due, cash, unmet, label?, party? } Figures in USD m
    events          { day, label }[] vertical rules, such as when funding tightens
    day, onDayChange  controlled day cursor (number or null); uncontrolled when omitted
    yTitle          axis title (default "Free cash, USD millions")

  The labels of a failure (due, short, cash) take the side of the failure rule and the height,
  nearest their marks, where they stay inside the plot and cross neither the cash line nor an
  event rule; marks that nearly meet get one label row each. At 375px the lane keeps one tick
  per obligation, the labels give way to the shortfall alone above the plot when neither side
  has room, and day ticks thin to every tenth day.
*/
import { motion } from "motion/react";
import { useMemo, type KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import { formatDay } from "../ui/format";
import { sourceAttrs } from "../ui/Num";
import { AxisX, AxisY, dayTicks, linearTicks, yTickWidth } from "./Axis";
import { ChartFrame, PlotSvg, useFrame } from "./ChartFrame";
import { stepKey, textWidth, useActive } from "./interaction";
import { HatchDefs, useHatch } from "./glyphs";
import { ChartNum, valueText } from "./num";
import { DUR_STATE, EASE, niceCeil } from "./theme";

export type RunwayDay = { day: number; cash: Figure };
export type RunwayObligation = {
  key: string;
  day: number;
  amount: Figure;
  label: string;
  party?: string;
  status?: string;
  statusLabel?: string;
};
export type RunwayFailure = { day: number; due: Figure; cash: Figure; unmet: Figure; label?: string; party?: string };

type RunwayProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  horizon: number;
  days: RunwayDay[];
  opening?: Figure;
  obligations?: RunwayObligation[];
  failure?: RunwayFailure | null;
  events?: { day: number; label: string }[];
  day?: number | null;
  onDayChange?: (day: number | null) => void;
  yTitle?: string;
};

const v = (f: Figure | undefined) => (f && f.value !== null ? f.value : 0);

export function Runway({
  title,
  reading,
  note,
  level,
  horizon,
  days,
  opening,
  obligations = [],
  failure,
  events = [],
  day: dayIn,
  onDayChange,
  yTitle = "Free cash, USD millions",
}: RunwayProps) {
  const series = useMemo(() => (opening ? [{ day: 0, cash: opening }, ...days] : days), [days, opening]);
  const dayList = series.map((d) => d.day);
  const toIndex = (d: number | null | undefined) => (d === null || d === undefined ? (d as null | undefined) : Math.max(0, dayList.indexOf(d)));
  const [active, setActive] = useActive(
    series.length,
    dayIn === undefined ? undefined : toIndex(dayIn),
    onDayChange ? (i) => onDayChange(i === null ? null : (series[i]?.day ?? null)) : undefined,
  );
  const current = active !== null ? series[active] : null;
  const byDay = useMemo(() => {
    const m = new Map<number, RunwayObligation[]>();
    obligations.forEach((o) => m.set(o.day, [...(m.get(o.day) ?? []), o]));
    return m;
  }, [obligations]);
  const maxAmount = Math.max(1e-9, ...obligations.map((o) => Math.abs(v(o.amount))));

  const readout = current ? (
    <DayReadout day={current} dues={byDay.get(current.day) ?? []} failure={failure && failure.day === current.day ? failure : null} />
  ) : failure ? (
    <>
      <strong className="is-ember">Payment missed on {formatDay(failure.day)}</strong>
      {failure.label && <span>{failure.label}</span>}
      <span>
        Due <ChartNum figure={failure.due} />
      </span>
      <span>
        Cash <ChartNum figure={failure.cash} />
      </span>
      <span className="is-ember">
        Short by <ChartNum figure={failure.unmet} />
      </span>
    </>
  ) : (
    <span className="mbc-readout__hint">Every payment met through day {horizon}. Arrow keys or the pointer step through the days.</span>
  );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    const next = stepKey(e, active, series.length);
    if (next !== undefined) setActive(next);
  };

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      height={(w) => (w < 560 ? 330 : 400)}
      exact={{
        caption: title,
        columns: [
          { key: "day", header: "Business day" },
          { key: "cash", header: "Free cash", align: "right" },
          { key: "due", header: "Falling due" },
        ],
        rows: series.map((d) => ({
          day: d.day === 0 ? "Opening" : formatDay(d.day),
          cash: d.cash,
          due: (byDay.get(d.day) ?? []).length ? (
            <span className="mbc-due-list">
              {(byDay.get(d.day) ?? []).map((o) => (
                <span key={o.key}>
                  {o.label}
                  {o.party ? `, ${o.party}` : ""}: <ChartNum figure={o.amount} digits={Math.abs(v(o.amount)) < 0.01 ? 4 : 2} />
                  {o.statusLabel ? ` (${o.statusLabel})` : ""}
                </span>
              ))}
            </span>
          ) : (
            "None"
          ),
        })),
      }}
    >
      {({ width, height, readoutId }) => (
        <RunwayPlot
          width={width}
          height={height}
          readoutId={readoutId}
          title={title}
          horizon={horizon}
          series={series}
          byDay={byDay}
          maxAmount={maxAmount}
          failure={failure ?? null}
          events={events}
          active={active}
          setActive={setActive}
          onKeyDown={keyDown}
          yTitle={yTitle}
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
  horizon: number;
  series: RunwayDay[];
  byDay: Map<number, RunwayObligation[]>;
  maxAmount: number;
  failure: RunwayFailure | null;
  events: { day: number; label: string }[];
  active: number | null;
  setActive: (i: number | null) => void;
  onKeyDown: (e: KeyboardEvent<SVGSVGElement>) => void;
  yTitle: string;
};

function RunwayPlot({ width, height, readoutId, title, horizon, series, byDay, maxAmount, failure, events, active, setActive, onKeyDown, yTitle }: PlotProps) {
  const { reduce } = useFrame();
  const hatch = useHatch();
  const narrow = width < 560;
  const top = Math.max(...series.map((d) => v(d.cash)), failure ? v(failure.due) : 0, 1);
  const yMax = niceCeil(top * 1.08);
  const yTicks = linearTicks(0, yMax, narrow ? 3 : 4);
  // Rows above the plot, from the plot upwards: the shortfall label (narrow widths only), the
  // event labels at their rules, then the axis title on a row of its own.
  const shortRow = failure && narrow ? 18 : 0;
  const eventY = -9 - shortRow;
  const titleY = events.length ? eventY - 22 : -14 - shortRow;
  const margin = { top: 20 - titleY, right: narrow ? 12 : 28, bottom: 98, left: Math.max(36, yTickWidth(yTicks)) };
  const w = width - margin.left - margin.right;
  const h = height - margin.top - margin.bottom;
  const first = series[0]?.day ?? 0;
  const x = (d: number) => ((d - first) / Math.max(1, horizon - first)) * w;
  const y = (val: number) => h - (Math.max(0, val) / yMax) * h;

  let line = "";
  series.forEach((d, i) => {
    const px = x(d.day);
    const py = y(v(d.cash));
    line += i === 0 ? `M${px},${py}` : `H${px}V${py}`;
  });
  const last = series[series.length - 1];
  const area = series.length ? `${line}V${h}H${x(first)}Z` : "";
  const morph = { duration: reduce ? 0 : DUR_STATE, ease: EASE };
  const laneY = h + 38; // baseline of the lane is laneY + 24
  // What the failure labels must not cross: each run and drop of the stepped cash line, and the
  // event rules.
  const obstacles: Seg[] = [];
  series.forEach((d, i) => {
    if (i === 0) return;
    const px = x(series[i - 1].day);
    const py = y(v(series[i - 1].cash));
    const cx = x(d.day);
    obstacles.push({ x0: px, y0: py, x1: cx, y1: py }, { x0: cx, y0: py, x1: cx, y1: y(v(d.cash)) });
  });
  events.forEach((ev) => obstacles.push({ x0: x(ev.day), y0: eventY + 5, x1: x(ev.day), y1: h }));

  return (
    <PlotSvg
      width={width}
      height={height}
      margin={margin}
      label={`${title}. Left and right arrows move between days.`}
      describedBy={readoutId}
      focusable
      onKeyDown={onKeyDown}
      onPointer={(px) => {
        const d = Math.round(first + (px / w) * (horizon - first));
        const i = series.findIndex((s) => s.day === d);
        setActive(i >= 0 ? i : d > (last?.day ?? 0) ? series.length - 1 : 0);
      }}
      onLeave={() => setActive(null)}
      defs={<HatchDefs ids={hatch} />}
    >
      {() => (
        <>
          <AxisY scale={y} ticks={yTicks} width={w} title={yTitle} offset={margin.left} titleY={titleY} />
          <AxisX scale={x} ticks={dayTicks(horizon, w, first === 0 ? 1 : first)} y={h} width={w} />
          <text className="mbc-axis-title" x={0} y={h + 90}>
            Business day
          </text>

          {/* Lane of obligations falling due */}
          <text className="mbc-annot" x={-8} y={laneY + 24} textAnchor="end">
            Due
          </text>
          <line className="mbc-grid" x1={0} x2={w} y1={laneY + 24} y2={laneY + 24} />
          {[...byDay.entries()].map(([d, list]) =>
            list.map((o, k) => {
              const len = 3 + Math.sqrt(Math.abs(v(o.amount)) / maxAmount) * 19;
              const ox = x(d) + (k - (list.length - 1) / 2) * 3;
              const failed = o.status === "failed";
              return (
                <line
                  key={o.key}
                  x1={ox}
                  x2={ox}
                  y1={laneY + 24}
                  y2={laneY + 24 - len}
                  className={failed ? "mbc-due is-failed" : o.status && o.status !== "met" ? "mbc-due is-quiet" : "mbc-due"}
                  {...sourceAttrs(o.amount)}
                />
              );
            }),
          )}

          {events.map((ev) => {
            const ex = x(ev.day);
            const end = ex > w * 0.7;
            return (
              <g key={ev.label}>
                <line className="mbc-event-rule" x1={ex} x2={ex} y1={eventY + 5} y2={h} />
                <text className="mbc-annot" x={end ? ex + 1 : ex - 1} y={eventY} textAnchor={end ? "end" : "start"}>
                  {ev.label}
                </text>
              </g>
            );
          })}

          <motion.path className="mbc-area-liquid" initial={false} animate={{ d: area }} transition={morph} />
          <motion.path className="mbc-line is-liquid" initial={false} animate={{ d: line }} transition={morph} />
          {last && last.day < horizon && !failure && (
            <text className="mbc-annot" x={x(last.day) + 8} y={y(v(last.cash))} dy="-0.6em">
              Ledger ends {formatDay(last.day)}
            </text>
          )}

          {/* The day cursor goes under the failure marks, so the haloed failure labels stay
              whole when the cursor passes behind them. */}
          {active !== null && series[active] && (
            <g pointerEvents="none">
              <line className="mbc-cursor" x1={x(series[active].day)} x2={x(series[active].day)} y1={0} y2={h} />
              <line className="mbc-cursor" x1={x(series[active].day)} x2={x(series[active].day)} y1={h + 26} y2={laneY + 24} />
              <circle cx={x(series[active].day)} cy={y(v(series[active].cash))} r={5} className="mbc-dot-liquid" />
            </g>
          )}

          {failure && <FailureMark failure={failure} x={x} y={y} h={h} w={w} narrow={narrow} hatchId={hatch.shortfall} obstacles={obstacles} />}
        </>
      )}
    </PlotSvg>
  );
}

/** An axis-aligned stretch of a line in plot coordinates. */
type Seg = { x0: number; y0: number; x1: number; y1: number };

/** Half the height of a failure label's text box (12px type), with a pixel of air. */
const LABEL_HALF = 8;

function FailureMark({
  failure,
  x,
  y,
  h,
  w,
  narrow,
  hatchId,
  obstacles,
}: {
  failure: RunwayFailure;
  x: (d: number) => number;
  y: (val: number) => number;
  h: number;
  w: number;
  narrow: boolean;
  hatchId: string;
  obstacles: Seg[];
}) {
  const fx = x(failure.day);
  const due = y(v(failure.due));
  const cash = y(v(failure.cash));
  const dueText = `Due ${valueText(failure.due, v(failure.due))}`;
  const cashText = `Cash ${valueText(failure.cash, v(failure.cash))}`;
  const shortText = `Short ${valueText(failure.unmet, v(failure.unmet))}`;
  const gap = Math.abs(cash - due);

  // Label rows, top to bottom, at their natural heights: beside their own marks when the marks
  // are apart, otherwise one above the other centred on the pair, so they never meet.
  type LabelRow = { key: "due" | "short" | "cash"; text: string; y: number };
  const dueRow = (at: number): LabelRow => ({ key: "due", text: dueText, y: at });
  const cashRow = (at: number): LabelRow => ({ key: "cash", text: cashText, y: at });
  const mid = (due + cash) / 2;
  const rows: LabelRow[] =
    gap >= LABEL_HALF * 2
      ? [dueRow(due), ...(gap > 30 ? [{ key: "short" as const, text: shortText, y: mid }] : []), cashRow(cash)].sort((a, b) => a.y - b.y)
      : due <= cash
        ? [dueRow(mid - LABEL_HALF), cashRow(mid + LABEL_HALF)]
        : [cashRow(mid - LABEL_HALF), dueRow(mid + LABEL_HALF)];
  const widths = rows.map((r) => textWidth(r.text, 12.5) + 4);

  // The labels take a side of the failure rule (right first: the cash line ends at the failure)
  // and a vertical shift. The chosen place keeps every label inside the plot, clear of the y
  // ticks to the left and the day axis below, and crosses neither the cash line nor an event
  // rule; among such places the one nearest the marks wins.
  type Side = { lx: number; anchor: "start" | "end" };
  const span = (side: Side, tw: number) => (side.anchor === "start" ? [fx + 16, side.lx + tw] : [side.lx - tw, fx - 16]);
  const sides: Side[] = [
    { lx: fx + 18, anchor: "start" as const },
    { lx: fx - 18, anchor: "end" as const },
  ].filter((s) => widths.every((tw) => span(s, tw)[0] >= 0 && span(s, tw)[1] <= w));
  const hits = (side: Side, dy: number) => {
    let n = 0;
    rows.forEach((r, i) => {
      const [x0, x1] = span(side, widths[i]);
      const y0 = r.y + dy - LABEL_HALF;
      const y1 = r.y + dy + LABEL_HALF;
      obstacles.forEach((s) => {
        if (Math.max(s.x0, s.x1) >= x0 && Math.min(s.x0, s.x1) <= x1 && Math.max(s.y0, s.y1) >= y0 && Math.min(s.y0, s.y1) <= y1) n += 1;
      });
    });
    return n;
  };
  const top = rows[0].y - LABEL_HALF;
  const bottom = rows[rows.length - 1].y + LABEL_HALF;
  let best: { side: Side; dy: number; n: number } | null = null;
  for (let step = 0; step <= h && best?.n !== 0; step += 4) {
    for (const dy of step === 0 ? [0] : [-step, step]) {
      if (top + dy < 0 || bottom + dy > h - 1) continue;
      for (const side of sides) {
        const n = hits(side, dy);
        if (!best || n < best.n) best = { side, dy, n };
        if (n === 0) break;
      }
      if (best?.n === 0) break;
    }
  }
  const roomLeft = fx > w - fx;

  return (
    <g>
      <line className="mbc-fail-rule" x1={fx} x2={fx} y1={-6} y2={h} />
      <rect x={fx - 9} y={due} width={18} height={Math.max(1, cash - due)} fill={`url(#${hatchId})`} {...sourceAttrs(failure.unmet)} />
      <line className="mbc-fail-due" x1={fx - 16} x2={fx + 16} y1={due} y2={due} {...sourceAttrs(failure.due)} />
      <circle cx={fx} cy={cash} r={4.5} className="mbc-dot-liquid" {...sourceAttrs(failure.cash)} />
      {best || !narrow ? (
        <g>
          {rows.map((r) => {
            const lx = best ? best.side.lx : roomLeft ? fx - 18 : fx + 18;
            const anchor = best ? best.side.anchor : roomLeft ? "end" : "start";
            const fig = r.key === "due" ? failure.due : r.key === "cash" ? failure.cash : failure.unmet;
            return (
              <text
                key={r.key}
                className={`mbc-label mbc-halo ${r.key === "cash" ? "is-liquid" : "is-ember"}`}
                x={lx}
                y={r.y + (best?.dy ?? 0)}
                dy="0.34em"
                textAnchor={anchor}
                {...sourceAttrs(fig)}
              >
                {r.text}
              </text>
            );
          })}
        </g>
      ) : (
        <text className="mbc-label is-ember" x={roomLeft ? fx - 12 : fx + 12} y={-6} textAnchor={roomLeft ? "end" : "start"} {...sourceAttrs(failure.unmet)}>
          {shortText}
        </text>
      )}
    </g>
  );
}

function DayReadout({ day, dues, failure }: { day: RunwayDay; dues: RunwayObligation[]; failure: RunwayFailure | null }) {
  return (
    <>
      <strong>{day.day === 0 ? "Opening" : formatDay(day.day)}</strong>
      <span className="is-liquid">
        Free cash <ChartNum figure={day.cash} />
      </span>
      {failure && (
        <span className="is-ember">
          Missed: {failure.label ?? "payment"}, short by <ChartNum figure={failure.unmet} />
        </span>
      )}
      {dues.length === 0 ? (
        <span className="mbc-readout__hint">Nothing falls due</span>
      ) : (
        dues.slice(0, 3).map((o) => (
          <span key={o.key} className={o.status === "failed" ? "is-ember" : undefined}>
            {o.label}
            {o.party ? `, ${o.party}` : ""} <ChartNum figure={o.amount} digits={Math.abs(v(o.amount)) < 0.01 ? 4 : 2} />
            {o.statusLabel ? ` (${o.statusLabel})` : ""}
          </span>
        ))
      )}
      {dues.length > 3 && <span className="mbc-readout__hint">and {dues.length - 3} more in the exact figures</span>}
    </>
  );
}
