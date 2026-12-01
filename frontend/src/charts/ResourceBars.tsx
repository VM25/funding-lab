/*
  ResourceBars: stacked bars on the headroom line. Resources stack upward from the line
  (free solid teal, pledged hatched teal), obligations and shortfall stack downward
  (graphite, vermilion). A "none" segment is drawn as an outline with no fill.

  <ResourceBars title="Resources and obligations on day 5" reading="..."
    bars={[{ key: "d5", label: "Day 5",
             above: [{ key: "cash", label: "Free cash", state: "free", figure }],
             below: [{ key: "vm", label: "Variation margin", state: "owed", figure }] }]} />

  Props
    bars        { key, label, above: Segment[], below: Segment[] }[]
                Segment = { key, label, state: "free" | "pledged" | "owed" | "fail" | "none", figure }
                figure.unit is "usd_m"; values are magnitudes (positive), direction comes from above/below
    yLabel      axis title (default "USD millions")
    lineLabel   text on the headroom line (default "Payment line")
    segmentLabels  write values inside segments tall enough to hold them (default true)
*/
import { scaleBand, scaleLinear } from "d3-scale";
import type { Figure } from "../data/core";
import { DataTable } from "../ui/DataTable";
import { figureText, sourceAttrs } from "../ui/Num";
import { formatValue } from "../ui/format";
import type { ResourceState } from "../ui/labels";
import { STATE_LABEL } from "../ui/labels";
import { AxisLeft, HeadroomRule } from "./Axis";
import { ChartFrame } from "./ChartFrame";
import { StateKeys } from "./marks";
import { STATE_FILL } from "./series";

export type Segment = { key: string; label: string; state: ResourceState; figure: Figure };
export type ResourceBar = { key: string; label: string; above: Segment[]; below: Segment[] };

type Props = {
  title: string;
  reading: string;
  bars: ResourceBar[];
  yLabel?: string;
  lineLabel?: string;
  segmentLabels?: boolean;
};

const mag = (s: Segment) => Math.abs(s.figure.value ?? 0);

export function ResourceBars({ title, reading, bars, yLabel = "USD millions", lineLabel = "Payment line", segmentLabels = true }: Props) {
  const states = Array.from(new Set(bars.flatMap((b) => [...b.above, ...b.below].map((s) => s.state))));
  const order: ResourceState[] = ["free", "pledged", "owed", "fail", "none"];
  const top = Math.max(1, ...bars.map((b) => b.above.reduce((a, s) => a + mag(s), 0)));
  const bottom = Math.max(1, ...bars.map((b) => b.below.reduce((a, s) => a + mag(s), 0)));

  const rows = bars.flatMap((b) =>
    [...b.above.map((s) => ({ s, side: "Above the line" })), ...b.below.map((s) => ({ s, side: "Below the line" }))].map(({ s, side }) => ({
      key: `${b.key}-${s.key}`,
      bar: b.label,
      item: s.label,
      state: `${STATE_LABEL[s.state]}, ${side.toLowerCase()}`,
      figure: s.figure,
    })),
  );

  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={(w) => Math.min(460, Math.max(300, w * 0.42))}
      margin={{ top: 24, right: 16, bottom: 40, left: 64 }}
      minWidth={Math.max(360, bars.length * 72)}
      keys={<StateKeys states={order.filter((s) => states.includes(s))} />}
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "bar", header: "Bar" },
            { key: "item", header: "Item" },
            { key: "state", header: "State" },
            { key: "figure", header: yLabel, align: "right", num: { bare: true } },
          ]}
          rows={rows}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const y = scaleLinear().domain([-bottom, top]).range([innerHeight, 0]).nice();
        const x = scaleBand<string>()
          .domain(bars.map((b) => b.key))
          .range([0, innerWidth])
          .paddingInner(0.35)
          .paddingOuter(0.2);
        const bw = Math.min(x.bandwidth(), 132);
        const inset = (x.bandwidth() - bw) / 2;
        return (
          <>
            <AxisLeft
              scale={y}
              ticks={y.ticks(6)}
              format={(v) => formatValue(Math.abs(v), "usd_m", { bare: true, digits: 0 })}
              label={yLabel}
              innerWidth={innerWidth}
              innerHeight={innerHeight}
              grid
            />
            {bars.map((b) => {
              const x0 = (x(b.key) ?? 0) + inset;
              let up = 0;
              let down = 0;
              const seg = (s: Segment, dir: 1 | -1) => {
                const m = mag(s);
                const from = dir === 1 ? up : down;
                const to = from + m;
                if (dir === 1) up = to;
                else down = to;
                const yA = y(dir * from);
                const yB = y(dir * to);
                const yTop = Math.min(yA, yB);
                const hgt = Math.abs(yB - yA);
                const fill = s.state === "none" ? "none" : STATE_FILL[s.state];
                const light = s.state === "free" || s.state === "owed";
                return (
                  <g key={s.key} {...sourceAttrs(s.figure)} aria-label={`${b.label}, ${s.label}: ${figureText(s.figure)}`}>
                    <rect
                      className={`mb-rb__seg mb-rb__seg--${s.state}`}
                      x={x0}
                      y={yTop}
                      width={bw}
                      height={Math.max(0, hgt)}
                      fill={fill}
                    />
                    {segmentLabels && hgt >= 18 && bw >= 40 && (
                      <text
                        className={`mb-rb__val${light ? " is-light" : ""}${s.state === "pledged" ? " is-boxed" : ""}`}
                        x={x0 + 6}
                        y={yTop + 13}
                      >
                        {formatValue(m, "usd_m", { bare: true })}
                      </text>
                    )}
                  </g>
                );
              };
              return (
                <g key={b.key}>
                  {b.above.map((s) => seg(s, 1))}
                  {b.below.map((s) => seg(s, -1))}
                  <text className="mb-rb__bar" x={x0 + bw / 2} y={innerHeight + 22} textAnchor="middle">
                    {b.label}
                  </text>
                </g>
              );
            })}
            <HeadroomRule y={y(0)} x2={innerWidth} label={lineLabel} />
            <text className="mb-rb__side" x={4} y={12}>
              Resources
            </text>
            <text className="mb-rb__side" x={4} y={innerHeight - 6}>
              Obligations
            </text>
          </>
        );
      }}
    </ChartFrame>
  );
}
