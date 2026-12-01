/*
  SurvivalCurve: step curves of the share of trials still meeting every obligation (or the
  cumulative share that has failed) by business day, one curve per policy, labelled at the end.

  <SurvivalCurve title="Trials still paying, by day" reading="..."
    horizon={meta.horizon_days.value} measure="surviving"
    series={[{ policy: "waterfall", points: [{ day: 0, figure }, ...] }]} />

  Props
    series     { policy, label?, points: { day, figure }[] }[]   figure.unit "share" (a fraction)
    horizon    number of business days (from a dataset)
    measure    "surviving" (y label "Trials still meeting every payment, %") | "failed"
    yDomain    [min, max] as fractions; default fits the data and includes the top (1) for surviving
    yLabel     override the axis title
*/
import { extent } from "d3-array";
import { scaleLinear } from "d3-scale";
import { curveStepAfter, line } from "d3-shape";
import type { Figure } from "../data/core";
import { DataTable } from "../ui/DataTable";
import { sourceAttrs } from "../ui/Num";
import { formatDay, formatShare, shareDigits } from "../ui/format";
import { policyLabel, type PolicyKey } from "../ui/labels";
import { AxisBottom, AxisLeft } from "./Axis";
import { ChartFrame } from "./ChartFrame";
import { PolicyMarker } from "./marks";
import { POLICY_STYLE } from "./series";

export type SurvivalSeries = { policy: PolicyKey; label?: string; points: { day: number; figure: Figure }[] };

type Props = {
  title: string;
  reading: string;
  series: SurvivalSeries[];
  horizon: number;
  measure?: "surviving" | "failed";
  yDomain?: [number, number];
  yLabel?: string;
};

export function SurvivalCurve({ title, reading, series, horizon, measure = "surviving", yDomain, yLabel }: Props) {
  const all = series.flatMap((s) => s.points.map((p) => p.figure.value).filter((v): v is number => v !== null));
  const [lo, hi] = extent(all) as [number | undefined, number | undefined];
  const domain: [number, number] =
    yDomain ?? (measure === "surviving" ? [Math.max(0, (lo ?? 0) - 0.02), 1] : [0, Math.min(1, (hi ?? 0.01) * 1.1 || 0.01)]);
  const days = Array.from(new Set(series.flatMap((s) => s.points.map((p) => p.day)))).sort((a, b) => a - b);

  const rows = days.map((d) => {
    const row: Record<string, unknown> = { key: String(d), day: formatDay(d) };
    for (const s of series) row[s.policy] = s.points.find((p) => p.day === d)?.figure ?? "";
    return row;
  });

  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={(w) => Math.min(420, Math.max(280, w * 0.4))}
      margin={{ top: 16, right: 150, bottom: 52, left: 64 }}
      minWidth={540}
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "day", header: "Business day" },
            ...series.map((s) => ({ key: s.policy, header: s.label ?? policyLabel(s.policy), align: "right" as const })),
          ]}
          rows={rows}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([0, horizon]).range([0, innerWidth]);
        const y = scaleLinear().domain(domain).range([innerHeight, 0]).nice();
        const mk = line<{ day: number; figure: Figure }>()
          .defined((p) => p.figure.value !== null)
          .x((p) => x(p.day))
          .y((p) => y(p.figure.value as number))
          .curve(curveStepAfter);

        // End labels, nudged apart so they never overlap.
        const ends = series
          .map((s) => {
            const last = [...s.points].reverse().find((p) => p.figure.value !== null);
            return { s, last, y: last ? y(last.figure.value as number) : 0 };
          })
          .filter((e) => e.last)
          .sort((a, b) => a.y - b.y);
        for (let i = 1; i < ends.length; i += 1) if (ends[i].y - ends[i - 1].y < 16) ends[i].y = ends[i - 1].y + 16;

        return (
          <>
            <AxisLeft
              scale={y}
              ticks={y.ticks(5)}
              format={(v) => formatShare(v, v === 0 ? 0 : Math.min(2, shareDigits(v)))}
              label={yLabel ?? (measure === "surviving" ? "Trials still meeting every payment, %" : "Trials with a missed payment, %")}
              innerWidth={innerWidth}
              innerHeight={innerHeight}
              grid
            />
            {series.map((s) => {
              const st = POLICY_STYLE[s.policy];
              return (
                <g key={s.policy} className="mb-sv__series">
                  <path d={mk(s.points) ?? ""} fill="none" stroke={st.color} strokeWidth={2.5} strokeDasharray={st.dash} />
                  {s.points
                    .filter((p) => p.figure.value !== null)
                    .map((p) => (
                      <circle key={p.day} {...sourceAttrs(p.figure)} cx={x(p.day)} cy={y(p.figure.value as number)} r={5} className="mb-sv__hit">
                        <title>{`${s.label ?? policyLabel(s.policy)}, ${formatDay(p.day).toLowerCase()}: ${formatShare(p.figure.value as number)}`}</title>
                      </circle>
                    ))}
                </g>
              );
            })}
            {ends.map(({ s, last, y: ly }) => (
              <g key={s.policy} className="mb-sv__end">
                <PolicyMarker policy={s.policy} x={x(last!.day)} y={y(last!.figure.value as number)} size={9} />
                <text x={innerWidth + 12} y={ly} dy="0.32em">
                  {s.label ?? policyLabel(s.policy)}
                </text>
              </g>
            ))}
            <AxisBottom
              scale={x}
              ticks={x.ticks(6).filter(Number.isInteger)}
              format={(d) => String(d)}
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
