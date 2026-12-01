import { useMemo, useState, type ReactNode } from "react";
import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import type { Replay, StressScenariosData } from "../../data/stress-scenarios";
import type { Series } from "../../data/stress";
import type { Figure } from "../../data/core";
import { useDataset } from "../../data/core";
import { AxisBottom, AxisLeft, ChartFrame, HeadroomRule, MarkerPath, POLICY_STYLE, PolicyMarker } from "../../charts";
import { DatasetGate, DataTable, formatDay, formatValue, shareDigits, sourceAttrs, type PolicyKey } from "../../ui";
import { dayFigure, POLICY_SLUG } from "./model";

type Props = { horizon: Figure };

export function PathExplorer({ horizon }: Props) {
  const state = useDataset<StressScenariosData>("stress-scenarios");
  return (
    <section className="mb-stack stress__section" aria-labelledby="stress-path-h">
      <h2 id="stress-path-h" className="mb-h2">
        How does a failure unfold day by day?
      </h2>
      <DatasetGate state={state} shape="chart">
        {(sd) => (sd.replays.length ? <Explorer sd={sd} horizon={horizon} /> : <p className="mb-small">Not computed.</p>)}
      </DatasetGate>
    </section>
  );
}

function firstFailure(r: Replay): number | undefined {
  const days = r.policies.flatMap((p) => (p.outcome.failed && p.outcome.failureDay?.value != null ? [p.outcome.failureDay.value] : []));
  return days.length ? Math.min(...days) : undefined;
}

function Explorer({ sd, horizon }: { sd: StressScenariosData; horizon: Figure }) {
  const [replayKey, setReplayKey] = useState(sd.replays[0].key);
  const replay = sd.replays.find((r) => r.key === replayKey) ?? sd.replays[0];
  const scenario = sd.scenarios.find((s) => s.key === replay.scenario.key);
  const last = (horizon.value ?? replay.market.equityChange.values.length - 1) as number;
  const failDay = firstFailure(replay);
  const [day, setDay] = useState<number>(failDay ?? (scenario?.onsetDay.value ?? 0));
  const onset = scenario?.onsetDay.value ?? undefined;

  const choose = (key: string) => {
    setReplayKey(key);
    const next = sd.replays.find((r) => r.key === key);
    if (next) setDay(firstFailure(next) ?? onset ?? 0);
  };
  const go = (d: number) => setDay(Math.max(0, Math.min(last, d)));

  return (
    <>
      <p className="stress__lede">
        {sd.notes.catalogue} Each case below is one published scenario shown under every policy.
      </p>
      <fieldset className="stress__cases">
        <legend className="mb-seg__legend">Scenario</legend>
        {sd.replays.map((r) => (
          <label key={r.key} className={`stress__case mb-press${r.key === replay.key ? " is-checked" : ""}`}>
            <input type="radio" name="stress-case" value={r.key} checked={r.key === replay.key} onChange={() => choose(r.key)} />
            <span className="stress__case-mark" aria-hidden="true" />
            <span className="stress__case-text">
              <strong>{r.scenario.label}</strong>
              <span>
                {r.fund.label}, {r.funding.label}, {r.standby.label}
              </span>
            </span>
          </label>
        ))}
      </fieldset>
      {scenario && <p className="stress__scen-desc">{scenario.description}</p>}

      <div className="stress__stepper" role="group" aria-label="Step through business days">
        <button type="button" className="mb-button mb-press" onClick={() => go(day - 1)} disabled={day <= 0}>
          Previous day
        </button>
        <label className="stress__range">
          <span className="mb-visually-hidden">Business day</span>
          <input
            type="range"
            min={0}
            max={last}
            step={1}
            value={day}
            aria-valuetext={formatDay(day)}
            onChange={(e) => go(Number(e.target.value))}
          />
        </label>
        <button type="button" className="mb-button mb-press" onClick={() => go(day + 1)} disabled={day >= last}>
          Next day
        </button>
        {failDay !== undefined && (
          <button type="button" className="mb-button mb-press" onClick={() => go(failDay)} disabled={day === failDay}>
            First missed payment
          </button>
        )}
        <output className="stress__day" aria-live="polite">
          {formatDay(day)}
        </output>
      </div>

      <div className="stress__market">
        <MarketChart
          title="Equity index, change since the opening close"
          reading="Path of the equity total-return index in this scenario; the move begins on the start day and is then held."
          series={replay.market.equityChange}
          yLabel="Change, %"
          day={day}
          last={last}
          onset={onset}
        />
        <MarketChart
          title="Five-year Treasury zero rate"
          reading="Path of the five-year zero rate in this scenario, continuously compounded."
          series={replay.market.fiveYearRate}
          yLabel="Rate, %"
          day={day}
          last={last}
          onset={onset}
        />
      </div>

      <LiquidityChart replay={replay} day={day} last={last} onset={onset} note={sd.notes.headroom} />
      <DayReadout replay={replay} day={day} />
      <p className="mb-small">{sd.notes.optimising}</p>
    </>
  );
}

/**
  Source attributes for a line that draws a whole published series: tagged with the series
  itself and its last published value; a series with no published value draws nothing and
  carries no tag.
*/
function seriesAttrs(series: Series) {
  const shown = series.values.filter((v): v is number => v !== null);
  if (!shown.length) return {};
  return sourceAttrs({ value: shown[shown.length - 1], unit: series.unit, status: series.status, source: series.source });
}

function pctTick(v: number) {
  return formatValue(v, "share", { digits: v === 0 ? 0 : Math.min(2, shareDigits(v)) });
}

function MarketChart({ title, reading, series, yLabel, day, last, onset }: { title: string; reading: string; series: Series; yLabel: string; day: number; last: number; onset?: number }) {
  const vals = series.values.filter((v): v is number => v !== null);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const pad = (hi - lo) * 0.12 || Math.abs(hi) * 0.05 || 0.01;
  const current = dayFigure(series, day);
  return (
    <ChartFrame
      title={title}
      reading={reading}
      level={3}
      height={220}
      margin={{ top: 20, right: 20, bottom: 52, left: 64 }}
      minWidth={300}
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "day", header: "Business day" },
            { key: "fig", header: yLabel.replace(", %", ""), align: "right" },
          ]}
          rows={series.values.map((_, d) => ({ key: String(d), day: formatDay(d), fig: dayFigure(series, d) }))}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([0, last]).range([0, innerWidth]);
        const y = scaleLinear().domain([lo - pad, hi + pad]).range([innerHeight, 0]).nice();
        const path = line<number | null>()
          .defined((v) => v !== null)
          .x((_, i) => x(i))
          .y((v) => y(v as number))(series.values);
        return (
          <>
            <AxisLeft scale={y} ticks={y.ticks(4)} format={pctTick} label={yLabel} innerWidth={innerWidth} innerHeight={innerHeight} grid />
            {onset !== undefined && <line className="stress__onset" x1={x(onset)} x2={x(onset)} y1={0} y2={innerHeight} />}
            <path d={path ?? ""} className="stress__mline" {...seriesAttrs(series)} />
            <g className="stress__cursor" data-motion="move" style={{ transform: `translateX(${x(day)}px)` }}>
              <line y1={0} y2={innerHeight} />
            </g>
            {current.value !== null && (
              <g className="stress__dot" data-motion="move" style={{ transform: `translate(${x(day)}px, ${y(current.value)}px)` }}>
                <circle r={4.5} className="stress__cursor-dot" />
              </g>
            )}
            {current.value !== null && (
              <text className="stress__cursor-val" x={x(day) > innerWidth * 0.7 ? x(day) - 8 : x(day) + 8} y={10} textAnchor={x(day) > innerWidth * 0.7 ? "end" : "start"} {...sourceAttrs(current)}>
                {formatValue(current.value, current.unit, { digits: 2 })}
              </text>
            )}
            <AxisBottom scale={x} ticks={x.ticks(6)} label="Business day" innerWidth={innerWidth} innerHeight={innerHeight} />
          </>
        );
      }}
    </ChartFrame>
  );
}

function LiquidityChart({ replay, day, last, onset, note }: { replay: Replay; day: number; last: number; onset?: number; note: string }) {
  const all = replay.policies.flatMap((p) => p.headroom.values.filter((v): v is number => v !== null));
  const lo = Math.min(0, ...all);
  const hi = Math.max(0, ...all);
  const pad = (hi - lo) * 0.08 || 1;
  const failures = new Map<number, { figure: Figure; names: string[] }>();
  for (const p of replay.policies) {
    const fdFig = p.outcome.failureDay;
    const d = fdFig?.value;
    if (p.outcome.failed && fdFig && d != null) failures.set(d, { figure: fdFig, names: [...(failures.get(d)?.names ?? []), p.label] });
  }
  const table = (
    <DataTable
      caption="Headroom by business day and policy, USD millions"
      hideCaption
      rowKey="key"
      columns={[{ key: "day", header: "Business day" }, ...replay.policies.map((p) => ({ key: p.key, header: p.label, align: "right" as const, num: { bare: true } }))]}
      rows={replay.market.equityChange.values.map((_, d) => {
        const row: Record<string, unknown> = { key: String(d), day: formatDay(d) };
        for (const p of replay.policies) row[p.key] = dayFigure(p.headroom, d);
        return row;
      })}
    />
  );
  return (
    <ChartFrame
      title="Headroom against the payment line"
      reading={`${note} Each line is one policy; a line ends where that policy misses a payment.`}
      height={(w) => Math.min(460, Math.max(320, w * 0.38))}
      margin={{ top: 28, right: 124, bottom: 52, left: 64 }}
      minWidth={600}
      table={table}
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([0, last]).range([0, innerWidth]);
        const y = scaleLinear().domain([lo - pad, hi + pad]).range([innerHeight, 0]).nice();
        const zero = y(0);
        // End labels for policies that do not fail, spread so they do not overlap.
        const ends = replay.policies
          .filter((p) => !p.outcome.failed)
          .map((p) => {
            const vals = p.headroom.values;
            let i = vals.length - 1;
            while (i > 0 && vals[i] === null) i -= 1;
            return { p, y: y(vals[i] ?? 0) };
          })
          .sort((a, b) => a.y - b.y);
        for (let i = 1; i < ends.length; i += 1) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
        return (
          <>
            <rect className="stress__shortfall-zone" x={0} y={zero} width={innerWidth} height={Math.max(0, innerHeight - zero)} />
            <AxisLeft scale={y} grid label="Headroom, USD millions" innerWidth={innerWidth} innerHeight={innerHeight} format={(v) => formatValue(v, "usd_m", { bare: true, digits: 0 })} />
            {onset !== undefined && (
              <g>
                <line className="stress__onset" x1={x(onset)} x2={x(onset)} y1={-8} y2={innerHeight} />
                <text className="stress__onset-label" x={x(onset) + 5} y={-12}>
                  Move begins
                </text>
              </g>
            )}
            <HeadroomRule y={zero} x2={innerWidth} label="Payment line" />
            {replay.policies.map((p) => {
              const slug = POLICY_SLUG[p.key] as PolicyKey;
              const style = POLICY_STYLE[slug];
              const d = line<number | null>()
                .defined((v) => v !== null)
                .x((_, i) => x(i))
                .y((v) => y(v as number))(p.headroom.values);
              return (
                <path
                  key={p.key}
                  d={d ?? ""}
                  fill="none"
                  stroke={style.color}
                  strokeWidth={2.25}
                  strokeDasharray={style.dash}
                  {...seriesAttrs(p.headroom)}
                />
              );
            })}
            {[...failures.entries()].map(([fd, { figure, names }], i) => (
              <g key={fd} className="stress__fail-mark">
                <line x1={x(fd)} x2={x(fd)} y1={zero} y2={innerHeight} />
                <text x={x(fd) + 6} y={innerHeight - 8 - i * 30}>
                  <tspan x={x(fd) + 6}>
                    Missed,{" "}
                  </tspan>
                  <tspan {...sourceAttrs(figure)}>{formatDay(fd)}</tspan>
                  <tspan x={x(fd) + 6} dy="1.2em">
                    {names.join(", ")}
                  </tspan>
                </text>
              </g>
            ))}
            {ends.map(({ p, y: ly }) => (
              <g key={p.key} className="stress__endlabel">
                <PolicyMarker policy={POLICY_SLUG[p.key] as PolicyKey} x={innerWidth + 10} y={ly} size={8} />
                <text x={innerWidth + 18} y={ly} dy="0.32em">
                  {p.label}
                </text>
              </g>
            ))}
            <g className="stress__cursor" data-motion="move" style={{ transform: `translateX(${x(day)}px)` }}>
              <line y1={-4} y2={innerHeight} />
            </g>
            {replay.policies.map((p) => {
              const v = p.headroom.values[day];
              if (v === null || v === undefined) return null;
              const slug = POLICY_SLUG[p.key] as PolicyKey;
              return (
                <g key={p.key} className="stress__dot" data-motion="move" style={{ transform: `translate(${x(day)}px, ${y(v)}px)` }}>
                  <MarkerPath shape={POLICY_STYLE[slug].marker} x={0} y={0} size={10} color={POLICY_STYLE[slug].color} />
                </g>
              );
            })}
            <AxisBottom scale={x} ticks={x.ticks(10)} label="Business day" innerWidth={innerWidth} innerHeight={innerHeight} />
          </>
        );
      }}
    </ChartFrame>
  );
}

function DayReadout({ replay, day }: { replay: Replay; day: number }) {
  const rows = useMemo(
    () =>
      replay.policies.map((p) => {
        const fdFig = p.outcome.failed ? p.outcome.failureDay : undefined;
        const fd = fdFig?.value ?? undefined;
        let status: ReactNode = "Paying";
        if (fd !== undefined && day === fd)
          status = `Missed: ${[p.outcome.obligation?.label, p.outcome.party?.label].filter(Boolean).join(" to ")}${p.outcome.numericalScale ? ", negligible failure" : ""}`;
        else if (fdFig && fd !== undefined && day > fd)
          status = (
            <>
              Failed on <span {...sourceAttrs(fdFig)}>{formatDay(fd)}</span>
            </>
          );
        return {
          key: p.key,
          label: p.label,
          policy: POLICY_SLUG[p.key] as PolicyKey,
          freeCash: dayFigure(p.freeCash, day),
          headroom: dayFigure(p.headroom, day),
          nav: dayFigure(p.nav, day),
          status,
          failing: fd !== undefined && day >= fd,
        };
      }),
    [replay, day],
  );
  return (
    <div className="stress__readout">
      <DataTable
        caption={`Position at close of ${formatDay(day)}, USD millions`}
        rowKey="key"
        columns={[
          {
            key: "label",
            header: "Policy",
            render: (r) => (
              <span className="mb-key">
                <svg width={14} height={14} aria-hidden="true" focusable="false">
                  <MarkerPath shape={POLICY_STYLE[r.policy].marker} x={7} y={7} size={9} color={POLICY_STYLE[r.policy].color} />
                </svg>
                {r.label}
              </span>
            ),
          },
          { key: "freeCash", header: "Free cash", align: "right", num: { bare: true } },
          { key: "headroom", header: "Headroom", align: "right", num: { bare: true } },
          { key: "nav", header: "Net asset value", align: "right", num: { bare: true } },
          {
            key: "status",
            header: "Status",
            render: (r) => <span className={r.failing ? "stress__status--fail" : undefined}>{r.status}</span>,
          },
        ]}
        rows={rows}
      />
      <p className="mb-small">After a missed payment nothing further settles, so later days read Not applicable.</p>
    </div>
  );
}
