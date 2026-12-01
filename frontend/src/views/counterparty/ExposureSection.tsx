/*
  Exposure profiles over the 30 business days, one panel per dealer on a shared scale:
  expected exposure, potential future exposure at 95% and 99% with their daily 95% intervals,
  then the summary statistics and, at close-out, the split into posted collateral at risk and
  replacement cost.
*/
import { useId, useMemo, useState } from "react";
import { area, line } from "d3-shape";
import { scaleLinear } from "d3-scale";
import type { Labelled } from "../../data/stress";
import type { CounterpartyExposureData, ExposureProfile } from "../../data/counterparty-exposure";
import { AxisBottom, AxisLeft, ChartFrame, SmallMultiples } from "../../charts";
import { DataTable, Notice, Num, Segmented, formatDay, formatValue, sourceAttrs } from "../../ui";
import type { Series } from "../../data/stress";
import type { Figure } from "../../data/core";
import { point, useSwapClass } from "./figures";

const MEASURES = ["current", "current_uncollateralised", "close_out", "close_out_uncollateralised"] as const;
type MeasureKey = (typeof MEASURES)[number];

const isCloseOut = (m: string) => m.startsWith("close_out");

type Line = { key: string; label: string; series: Series; cls: string };

function seriesMax(s: Series): number {
  const vals = [...s.values, ...(s.upper ?? [])].filter((v): v is number => v !== null && v !== undefined);
  return Math.max(0, ...vals);
}

function ProfileChart({ profile, horizon, yMax }: { profile: ExposureProfile; horizon: number; yMax: number }) {
  const lines: Line[] = [
    { key: "q99", label: "99%", series: profile.pfe.q99, cls: "q99" },
    { key: "q95", label: "95%", series: profile.pfe.q95, cls: "q95" },
    { key: "ee", label: "Expected", series: profile.expected, cls: "ee" },
  ];
  const days = Array.from({ length: horizon + 1 }, (_, d) => d);
  const rows = days.map((d) => ({
    key: d,
    day: formatDay(d),
    ee: point(profile.expected, d),
    se: point(profile.expectedStandardError, d),
    q95: point(profile.pfe.q95, d),
    q99: point(profile.pfe.q99, d),
    pos: point(profile.positiveShare, d),
  }));

  return (
    <ChartFrame
      level={3}
      title={`${profile.dealer.label}: ${profile.measure.label.toLowerCase()}`}
      reading="Expected exposure each business day, with potential future exposure at the 95% and 99% levels with daily 95% intervals."
      height={(w) => Math.min(340, Math.max(240, w * 0.6))}
      margin={{ top: 14, right: 72, bottom: 52, left: 60 }}
      minWidth={300}
      table={
        <DataTable
          caption={`${profile.dealer.label}, ${profile.measure.label.toLowerCase()}, by business day`}
          hideCaption
          rowKey="key"
          columns={[
            { key: "day", header: "Business day" },
            { key: "ee", header: "Expected exposure", align: "right" },
            { key: "se", header: "Standard error", align: "right", num: { digits: 4 } },
            { key: "q95", header: "Potential future exposure, 95%", align: "right", num: { interval: true } },
            { key: "q99", header: "Potential future exposure, 99%", align: "right", num: { interval: true } },
            { key: "pos", header: "Trials with positive exposure", align: "right" },
          ]}
          rows={rows}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([0, horizon]).range([0, innerWidth]);
        const y = scaleLinear().domain([0, yMax]).range([innerHeight, 0]).nice();
        return (
          <>
            <AxisLeft
              scale={y}
              ticks={y.ticks(5)}
              format={(v) => formatValue(v, "usd_m", { bare: true, digits: v === 0 ? 0 : 1 })}
              label="USD millions"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
              grid
            />
            {lines.map((l) => {
              const lo = l.series.lower;
              const hi = l.series.upper;
              const band =
                lo && hi
                  ? area<number>()
                      .defined((_, i) => lo[i] !== null && hi[i] !== null && lo[i] !== undefined && hi[i] !== undefined)
                      .x((_, i) => x(i))
                      .y0((_, i) => y(lo[i] as number))
                      .y1((_, i) => y(hi[i] as number))(days)
                  : null;
              const values = l.series.values.map((v) => (v === null ? Number.NaN : v));
              const d = line<number>()
                .defined((v) => !Number.isNaN(v))
                .x((_, i) => x(i))
                .y((v) => y(v))(values);
              const last = l.series.values[horizon];
              return (
                <g key={l.key} className={`counterparty__series counterparty__series--${l.cls}`} {...sourceAttrs({ unit: l.series.unit, status: l.series.status, source: l.series.source, value: last ?? null })}>
                  {band && <path className="counterparty__band" d={band} />}
                  {d && <path className="counterparty__line" d={d} />}
                  {last !== null && last !== undefined && (
                    <text className="counterparty__end" x={innerWidth + 8} y={y(last)} dy="0.32em">
                      {l.label}
                    </text>
                  )}
                </g>
              );
            })}
            <AxisBottom
              scale={x}
              ticks={[0, 5, 10, 15, 20, 25, 30].filter((t) => t <= horizon)}
              label="Business day"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}

function Stats({ profile, horizon, horizonFigure }: { profile: ExposureProfile; horizon: number; horizonFigure: Figure }) {
  const day = <span {...sourceAttrs(horizonFigure)}>{horizon}</span>;
  return (
    <dl className="counterparty__stats">
      <div>
        <dt>Expected positive exposure</dt>
        <dd>
          <Num figure={profile.expectedPositive} digits={3} />
        </dd>
      </div>
      <div>
        <dt>Effective expected positive exposure</dt>
        <dd>
          <Num figure={profile.effectiveExpectedPositive} digits={3} />
        </dd>
      </div>
      <div>
        <dt>Potential future exposure at 99%, day {day}</dt>
        <dd>
          <Num figure={point(profile.pfe.q99, horizon)} interval digits={3} />
        </dd>
      </div>
      <div>
        <dt>Trials with positive exposure, day {day}</dt>
        <dd>
          <Num figure={point(profile.positiveShare, horizon)} />
        </dd>
      </div>
      <div>
        <dt>Days with a 99% interval wider than the stated precision</dt>
        <dd>
          <Num figure={profile.pfe.q99.daysTargetNotMet} />
        </dd>
      </div>
    </dl>
  );
}

export function ExposureSection({ data, periods }: { data: CounterpartyExposureData; periods: Labelled[] }) {
  const uid = useId();
  const [measure, setMeasure] = useState<MeasureKey>("current");
  const [period, setPeriod] = useState<string>(periods[periods.length - 1]?.key ?? "10");
  const horizon = data.horizonDays.value ?? 30;
  const dealers = data.dealers.filter((d) => d.key !== "aggregate");

  const find = (dealer: string, m: string, p: string | null) =>
    data.profiles.find(
      (pr) => pr.dealer.key === dealer && pr.measure.key === m && (p === null ? pr.closeOutDays === null : String(pr.closeOutDays?.value) === p),
    );

  const p = isCloseOut(measure) ? period : null;
  const swap = useSwapClass(`${measure}-${p ?? ""}`);
  const selected = dealers.map((d) => ({ dealer: d, profile: find(d.key, measure, p) }));
  const yMax = useMemo(() => {
    const all = data.profiles.filter((pr) => pr.dealer.key !== "aggregate" && pr.measure.key === measure && (p === null || String(pr.closeOutDays?.value) === p));
    return Math.max(0.1, ...all.map((pr) => seriesMax(pr.pfe.q99)));
  }, [data.profiles, measure, p]);

  const measureOptions = MEASURES.map((m) => {
    const label = data.measures.find((x) => x.key === m)?.label ?? m;
    return { value: m, label };
  });
  const periodOptions = periods.map((pp) => ({ value: pp.key, label: pp.label }));

  const split = isCloseOut(measure) && measure === "close_out"
    ? dealers.map((d) => ({
        key: d.key,
        dealer: d.label,
        posted: find(d.key, "close_out_posted_collateral", period)?.expectedPositive,
        replacement: find(d.key, "close_out_replacement_cost", period)?.expectedPositive,
        total: find(d.key, "close_out", period)?.expectedPositive,
      }))
    : [];
  const periodLabel = periods.find((x) => x.key === period)?.label.toLowerCase() ?? "";

  return (
    <section className="counterparty__section" aria-labelledby={`${uid}-h`}>
      <h2 id={`${uid}-h`} className="mb-h2">
        How large could each exposure grow?
      </h2>
      <p className="mb-lede counterparty__lede">{data.notes.exposure}</p>
      <p className="mb-small counterparty__basis">
        Each dealer separately, never netted with the other. <Num figure={data.trials} /> trials, {data.market.label.toLowerCase()},{" "}
        {data.law.label.toLowerCase()}. {data.notes.engine}
      </p>

      <div className="counterparty__controls">
        <Segmented legend="Exposure measure" name={`${uid}-measure`} value={measure} options={measureOptions} onChange={(v) => setMeasure(v as MeasureKey)} />
        {isCloseOut(measure) && (
          <Segmented legend="Close-out period" name={`${uid}-period`} value={period} options={periodOptions} onChange={setPeriod} />
        )}
      </div>

      <div className={swap} key={`${measure}-${p ?? ""}`} data-motion="move">
        <SmallMultiples
          label="Exposure profile by dealer"
          minWidth={480}
          items={selected.map(({ dealer, profile }) => ({
            key: dealer.key,
            content: profile ? (
              <div className="counterparty__panel">
                <ProfileChart profile={profile} horizon={horizon} yMax={yMax} />
                <Stats profile={profile} horizon={horizon} horizonFigure={data.horizonDays} />
              </div>
            ) : (
              <p className="counterparty__none">
                {dealer.label}: <span className="mb-n--none"><span className="mb-n__none">Not computed</span></span>
              </p>
            ),
          }))}
        />
      </div>

      {split.length > 0 && (
        <div className="counterparty__split">
          <DataTable
            caption={`Expected positive exposure at close-out, ${periodLabel}`}
            rowKey="key"
            columns={[
              { key: "dealer", header: "Dealer" },
              { key: "posted", header: "Posted collateral at risk", align: "right", num: { digits: 3 } },
              { key: "replacement", header: "Replacement cost", align: "right", num: { digits: 3 } },
              { key: "total", header: "Exposure after collateral", align: "right", num: { digits: 3 } },
            ]}
            rows={split}
            note={data.notes.split}
          />
        </div>
      )}
      <Notice title="Limit">
        Potential future exposure is the 95th or 99th percentile level of modelled outcomes, not a cap. The 95% intervals cover sampling error from the number of trials, not error in the market assumptions.
      </Notice>
    </section>
  );
}
