/*
  DayClock: one business day as a horizontal clock of its deadlines (New York times from the
  data). What becomes available sits above the line of the day, in liquid; what falls due sits
  below it, in bone, or in ember when it is missed. A window such as "11:00 to 15:15" is drawn
  as a band on the line. Labels stack in lanes so they never overlap. Stepping through the
  events (pointer, arrow keys, or `activeKey` from outside) gives the exact figures in the
  readout.

  import { DayClock } from "../../charts";

  <DayClock
    title="Day 10, deadline by deadline"
    reading="The overnight repo repayment falls due at 15:15 with too little cash on hand."
    dayLabel="Day 10"
    events={[
      { key: "notice", time: "10:00", label: "Lender announces the rollover", side: "available" },
      { key: "repo", time: "15:15", from: "11:00", label: "Overnight repo repayment", side: "due",
        amount: figure, status: "failed", statusLabel: "Missed" },
    ]}
    activeKey={key} onActiveChange={setKey} />

  Props
    title, reading, note, level     as ChartFrame
    events          { key, time "HH:MM", from?, label, side: "due" | "available", detail?,
                    amount?: Figure, status?: "failed" | "met" | string, statusLabel? }[]
    dayLabel        names the day in the readout ("Day 10")
    activeKey, onActiveChange      controlled emphasis; uncontrolled when omitted

  Under 640px the clock turns vertical: time runs down the left edge and each event is one
  line to its right, so no label is ever squeezed.
*/
import { useMemo, type KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import { sourceAttrs } from "../ui/Num";
import { ChartFrame, PlotSvg } from "./ChartFrame";
import { stepKey, textWidth, useActive, wrapText } from "./interaction";
import { ChartNum, valueText } from "./num";

export type ClockEvent = {
  key: string;
  time: string;
  from?: string;
  label: string;
  side: "due" | "available";
  detail?: string;
  amount?: Figure;
  status?: string;
  statusLabel?: string;
};

type DayClockProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  events: ClockEvent[];
  dayLabel?: string;
  activeKey?: string | null;
  onActiveChange?: (key: string | null) => void;
};

const minutes = (t: string) => {
  const [h, m] = t.split(":").map(Number);
  return h * 60 + (m || 0);
};
const hhmm = (m: number) => `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;

function amountText(e: ClockEvent) {
  if (!e.amount || e.amount.value === null) return "";
  const val = e.amount.value;
  return valueText(e.amount, val, { digits: Math.abs(val) > 0 && Math.abs(val) < 0.01 ? 4 : 2 });
}

export function DayClock({ title, reading, note, level, events, dayLabel, activeKey, onActiveChange }: DayClockProps) {
  const sorted = useMemo(() => [...events].sort((a, b) => minutes(a.time) - minutes(b.time) || (a.side === b.side ? 0 : a.side === "available" ? -1 : 1)), [events]);
  const controlled = activeKey === undefined ? undefined : activeKey === null ? null : Math.max(0, sorted.findIndex((e) => e.key === activeKey));
  const [active, setActive] = useActive(sorted.length, controlled, onActiveChange ? (i) => onActiveChange(i === null ? null : sorted[i].key) : undefined);
  const cur = active !== null ? sorted[active] : (sorted.find((e) => e.status === "failed") ?? null);

  const readout = cur ? (
    <>
      <strong className={cur.status === "failed" ? "is-ember" : undefined}>
        {dayLabel ? `${dayLabel}, ` : ""}
        {cur.from ? `${cur.from} to ${cur.time}` : cur.time}
      </strong>
      <span>{cur.label}</span>
      {cur.amount && (
        <span className={cur.status === "failed" ? "is-ember" : cur.side === "available" ? "is-liquid" : undefined}>
          <ChartNum figure={cur.amount} digits={cur.amount.value !== null && Math.abs(cur.amount.value) < 0.01 && cur.amount.value !== 0 ? 4 : 2} />
        </span>
      )}
      {cur.statusLabel && <span className={cur.status === "failed" ? "is-ember" : undefined}>{cur.statusLabel}</span>}
      {cur.detail && <span className="mbc-readout__hint">{cur.detail}</span>}
    </>
  ) : (
    <span className="mbc-readout__hint">Arrow keys or the pointer step through the deadlines of the day.</span>
  );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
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
      height={(w) => (w < 640 ? sorted.length * 46 + 40 : 300)}
      exact={{
        caption: title,
        columns: [
          { key: "time", header: "Time (New York)" },
          { key: "what", header: "Event" },
          { key: "side", header: "Side" },
          { key: "amount", header: "Amount", align: "right" },
          { key: "status", header: "Outcome" },
        ],
        rows: sorted.map((e) => ({
          time: e.from ? `${e.from} to ${e.time}` : e.time,
          what: e.label,
          side: e.side === "due" ? "Falls due" : "Available",
          amount: e.amount ?? null,
          status: e.statusLabel ?? null,
        })),
      }}
    >
      {({ width, readoutId }) =>
        width < 640 ? (
          <VerticalClock width={width} events={sorted} active={active} setActive={setActive} onKeyDown={keyDown} readoutId={readoutId} title={title} />
        ) : (
          <HorizontalClock width={width} events={sorted} active={active} setActive={setActive} onKeyDown={keyDown} readoutId={readoutId} title={title} />
        )
      }
    </ChartFrame>
  );
}

type ClockPlotProps = {
  width: number;
  events: ClockEvent[];
  active: number | null;
  setActive: (i: number | null) => void;
  onKeyDown: (e: KeyboardEvent<SVGSVGElement>) => void;
  readoutId: string;
  title: string;
};

const LANE = 36;

function HorizontalClock({ width, events, active, setActive, onKeyDown, readoutId, title }: ClockPlotProps) {
  const all = events.flatMap((e) => [minutes(e.time), e.from ? minutes(e.from) : minutes(e.time)]);
  const t0 = Math.floor((Math.min(...all) - 30) / 60) * 60;
  const t1 = Math.ceil((Math.max(...all) + 30) / 60) * 60;
  const margin = { top: 12, right: 22, bottom: 12, left: 22 };
  const w = width - margin.left - margin.right;
  const x = (m: number) => ((m - t0) / (t1 - t0)) * w;

  // Greedy lanes per side: each label goes in the nearest lane where it does not overlap.
  const place = (side: "due" | "available") => {
    const lanes: number[] = [];
    const out = new Map<string, { lane: number; anchor: "start" | "end"; lx: number }>();
    events
      .filter((e) => e.side === side)
      .forEach((e) => {
        const ex = x(minutes(e.time));
        const tw = Math.max(textWidth(e.label, 12), textWidth(amountText(e) + (e.statusLabel ? `  ${e.statusLabel}` : ""), 11.5, true)) + 8;
        const anchor: "start" | "end" = ex + tw > w ? "end" : "start";
        const left = anchor === "start" ? ex : ex - tw;
        let lane = lanes.findIndex((right) => right + 14 < left);
        if (lane < 0) {
          lane = lanes.length;
          lanes.push(0);
        }
        lanes[lane] = left + tw;
        out.set(e.key, { lane, anchor, lx: anchor === "start" ? ex + 6 : ex - 6 });
      });
    return { lanes: Math.max(1, lanes.length), out };
  };
  const above = place("available");
  const below = place("due");
  const axisY = above.lanes * LANE + 34;
  const height = axisY + below.lanes * LANE + 40 + margin.top + margin.bottom;
  const ticks: number[] = [];
  for (let m = t0; m <= t1; m += 60) ticks.push(m);

  return (
    <PlotSvg
      width={width}
      height={height}
      margin={margin}
      label={`${title}. Left and right arrows move between deadlines.`}
      describedBy={readoutId}
      focusable
      onKeyDown={onKeyDown}
      onPointer={(px) => {
        let best = 0;
        let d = Infinity;
        events.forEach((e, i) => {
          const dist = Math.abs(x(minutes(e.time)) - px);
          if (dist < d) {
            d = dist;
            best = i;
          }
        });
        setActive(best);
      }}
      onLeave={() => setActive(null)}
    >
      {() => (
        <>
          <line className="mbc-clock-line" x1={0} x2={w} y1={axisY} y2={axisY} />
          {ticks.map((m) => (
            <g key={m} aria-hidden="true">
              <line className="mbc-baseline" x1={x(m)} x2={x(m)} y1={axisY - 4} y2={axisY + 4} />
              <text className="mbc-tick mb-figure" x={x(m)} y={height - margin.top - margin.bottom - 6} textAnchor="middle">
                {hhmm(m)}
              </text>
            </g>
          ))}
          <text className="mbc-annot" x={0} y={axisY - 10}>
            Available
          </text>
          <text className="mbc-annot" x={0} y={axisY + 20}>
            Falls due
          </text>
          {events.map((e) =>
            e.from ? (
              <rect
                key={`w-${e.key}`}
                className={e.status === "failed" ? "mbc-window is-failed" : "mbc-window"}
                x={x(minutes(e.from))}
                y={axisY - 3}
                width={Math.max(2, x(minutes(e.time)) - x(minutes(e.from)))}
                height={6}
                rx={3}
              />
            ) : null,
          )}
          {events.map((e, i) => {
            const pos = (e.side === "due" ? below : above).out.get(e.key);
            if (!pos) return null;
            const ex = x(minutes(e.time));
            const up = e.side === "available";
            const ly = up ? axisY - 22 - pos.lane * LANE : axisY + 40 + pos.lane * LANE;
            const failed = e.status === "failed";
            const hot = active === i;
            const tone = failed ? "is-ember" : up ? "is-liquid" : hot ? "is-strong" : "";
            const amt = amountText(e);
            return (
              <g key={e.key} className={hot ? "mbc-clock-ev is-hot" : "mbc-clock-ev"}>
                <line className={failed ? "mbc-stem is-failed" : up ? "mbc-stem is-liquid" : "mbc-stem"} x1={ex} x2={ex} y1={axisY} y2={up ? ly + 8 : ly - 14} />
                <circle className={failed ? "mbc-clock-dot is-failed" : up ? "mbc-clock-dot is-liquid" : "mbc-clock-dot"} cx={ex} cy={axisY} r={hot ? 5 : 3.5} />
                <text className={`mbc-label ${tone}`} x={pos.lx} y={up ? ly - 12 : ly} textAnchor={pos.anchor}>
                  {e.label}
                </text>
                {(amt || e.statusLabel) && (
                  <text className={`mbc-value mb-figure${failed ? " is-ember" : ""}`} x={pos.lx} y={up ? ly + 3 : ly + 15} textAnchor={pos.anchor} {...(e.amount ? sourceAttrs(e.amount) : {})}>
                    {amt}
                    {e.statusLabel ? (amt ? `  ${e.statusLabel}` : e.statusLabel) : ""}
                  </text>
                )}
              </g>
            );
          })}
        </>
      )}
    </PlotSvg>
  );
}

function VerticalClock({ width, events, active, setActive, onKeyDown, readoutId, title }: ClockPlotProps) {
  const margin = { top: 8, right: 8, bottom: 8, left: 52 };
  const w = width - margin.left - margin.right;
  const textW = Math.max(80, w - 18);
  const LINE = 15;
  // Each deadline gets as many lines as its words need: the event, then when and how much, then
  // the outcome. Nothing is cut short.
  const rows = events.map((e) => {
    const up = e.side === "available";
    const amt = amountText(e);
    const label = wrapText(e.label, textW, 12.5, 4);
    const when = `${up ? "Available" : "Falls due"}${e.from ? ` ${e.from} to ${e.time}` : ""}`;
    const amountInline = !!amt && textWidth(when, 12) + 10 + textWidth(amt, 12, true) <= textW;
    const status = e.statusLabel ? wrapText(e.statusLabel, textW, 12.5, 3) : [];
    const lines = label.length + 1 + (amt && !amountInline ? 1 : 0) + status.length;
    return { e, up, amt, label, when, amountInline, status, height: lines * LINE + 16 };
  });
  const tops: number[] = [];
  rows.reduce((y, r) => {
    tops.push(y);
    return y + r.height;
  }, 0);
  const total = rows.reduce((t, r) => t + r.height, 0);
  const height = total + margin.top + margin.bottom;
  const rowAt = (py: number) => {
    let i = 0;
    while (i < tops.length - 1 && py >= tops[i + 1]) i += 1;
    return i;
  };
  return (
    <PlotSvg
      width={width}
      height={height}
      margin={margin}
      label={`${title}. Up and down arrows move between deadlines.`}
      describedBy={readoutId}
      focusable
      onKeyDown={onKeyDown}
      onPointer={(_, py) => setActive(rowAt(py))}
      onLeave={() => setActive(null)}
    >
      {() => (
        <>
          <line className="mbc-clock-line" x1={0} x2={0} y1={0} y2={total} />
          {rows.map((r, i) => {
            const { e, up, amt } = r;
            const top = tops[i];
            const cy = top + 16;
            const failed = e.status === "failed";
            const hot = active === i;
            const showTime = i === 0 || events[i - 1].time !== e.time || events[i - 1].from !== e.from;
            const whenY = cy + r.label.length * LINE;
            const amountY = r.amountInline ? whenY : whenY + LINE;
            const statusY = (amt && !r.amountInline ? amountY : whenY) + LINE;
            return (
              <g key={e.key}>
                {hot && <rect className="mbc-rowhot" x={-margin.left} y={top} width={width} height={r.height} />}
                {showTime && (
                  <text className="mbc-tick mb-figure" x={-12} y={cy} dy="0.34em" textAnchor="end">
                    {e.time}
                  </text>
                )}
                <circle className={failed ? "mbc-clock-dot is-failed" : up ? "mbc-clock-dot is-liquid" : "mbc-clock-dot"} cx={0} cy={cy} r={hot ? 5 : 4} />
                <text className={`mbc-label ${failed ? "is-ember" : hot ? "is-strong" : ""}`} x={14} y={cy}>
                  {r.label.map((line, k) => (
                    <tspan key={k} x={14} dy={k === 0 ? "0.34em" : LINE}>
                      {line}
                    </tspan>
                  ))}
                </text>
                <text className="mbc-value is-muted" x={14} y={whenY} dy="0.34em">
                  {r.when}
                </text>
                {amt && (
                  <text
                    className={`mbc-value mb-figure${failed ? " is-ember" : ""}`}
                    x={r.amountInline ? 14 + textWidth(r.when, 12) + 10 : 14}
                    y={amountY}
                    dy="0.34em"
                    {...(e.amount ? sourceAttrs(e.amount) : {})}
                  >
                    {amt}
                  </text>
                )}
                {r.status.length > 0 && (
                  <text className={`mbc-value${failed ? " is-ember" : " is-muted"}`} x={14} y={statusY}>
                    {r.status.map((line, k) => (
                      <tspan key={k} x={14} dy={k === 0 ? "0.34em" : LINE}>
                        {line}
                      </tspan>
                    ))}
                  </text>
                )}
              </g>
            );
          })}
        </>
      )}
    </PlotSvg>
  );
}
