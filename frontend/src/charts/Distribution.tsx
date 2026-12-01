/*
  Distribution: a histogram of published bins, with optional marker lines (median, a quantile)
  and an optional threshold: bins wholly below it take the shortfall treatment, others the
  free-resource treatment. Without a threshold, bins are graphite.

  <Distribution title="Minimum headroom across trials" reading="..."
    bins={[{ x0: -2, x1: -1, figure }, ...]} xUnit="usd_m" threshold={0}
    markers={[{ label: "Median", figure }]} />

  Props
    bins       { x0, x1, figure }[]  bin edges in xUnit, figure = count (unit "count") or share
    xUnit      unit of the bin edges ("usd_m", "severity", "share", "days", ...)
    xLabel     axis title with unit (default from xUnit)
    yLabel     default "Trials" for counts, "% of trials" for shares
    threshold  optional x value of the headroom line (draws it vertically)
    markers    optional { label, figure }[] vertical marker lines with direct labels
*/
import { scaleLinear } from "d3-scale";
import type { Figure, Unit } from "../data/core";
import { DataTable } from "../ui/DataTable";
import { figureText, sourceAttrs } from "../ui/Num";
import { formatRange, formatValue, UNIT_LABEL } from "../ui/format";
import { AxisBottom, AxisLeft } from "./Axis";
import { ChartFrame } from "./ChartFrame";
import { StateKeys } from "./marks";

export type Bin = { x0: number; x1: number; figure: Figure };

type Props = {
  title: string;
  reading: string;
  bins: Bin[];
  xUnit: Unit;
  xLabel?: string;
  yLabel?: string;
  threshold?: number;
  markers?: { label: string; figure: Figure }[];
};

export function Distribution({ title, reading, bins, xUnit, xLabel, yLabel, threshold, markers = [] }: Props) {
  const yUnit = bins[0]?.figure.unit ?? "count";
  const xs = bins.flatMap((b) => [b.x0, b.x1]);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const yMax = Math.max(1e-9, ...bins.map((b) => b.figure.value ?? 0));
  const fmtX = (v: number) => formatValue(v, xUnit, { bare: true, digits: xUnit === "share" ? undefined : Number.isInteger(v) ? 0 : 1 });

  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={(w) => Math.min(380, Math.max(240, w * 0.34))}
      margin={{ top: 28, right: 20, bottom: 52, left: 64 }}
      minWidth={480}
      keys={threshold !== undefined ? <StateKeys states={["free", "fail"]} labels={{ free: "Above the payment line", fail: "Below the payment line" }} /> : undefined}
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "range", header: xLabel ?? UNIT_LABEL[xUnit] },
            { key: "figure", header: yLabel ?? (yUnit === "count" ? "Trials" : "% of trials"), align: "right" },
          ]}
          rows={bins.map((b) => ({ key: `${b.x0}`, range: formatRange(b.x0, b.x1, xUnit, { digits: undefined }), figure: b.figure }))}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([x0, x1]).range([0, innerWidth]);
        const y = scaleLinear().domain([0, yMax]).range([innerHeight, 0]).nice();
        return (
          <>
            <AxisLeft
              scale={y}
              ticks={y.ticks(4)}
              format={(v) => formatValue(v, yUnit, { digits: yUnit === "share" ? undefined : 0 })}
              label={yLabel ?? (yUnit === "count" ? "Trials" : "% of trials")}
              innerWidth={innerWidth}
              innerHeight={innerHeight}
              grid
            />
            {bins.map((b) => {
              const v = b.figure.value ?? 0;
              const state = threshold === undefined ? "owed" : b.x1 <= threshold ? "fail" : "free";
              return (
                <rect
                  key={b.x0}
                  {...sourceAttrs(b.figure)}
                  className={`mb-ds__bin mb-ds__bin--${state}`}
                  x={x(b.x0) + 0.5}
                  width={Math.max(0, x(b.x1) - x(b.x0) - 1)}
                  y={y(v)}
                  height={Math.max(0, innerHeight - y(v))}
                >
                  <title>{`${formatRange(b.x0, b.x1, xUnit)}: ${figureText(b.figure)}`}</title>
                </rect>
              );
            })}
            {threshold !== undefined && (
              <line className="mb-hr__line" x1={x(threshold)} x2={x(threshold)} y1={-8} y2={innerHeight} />
            )}
            {markers.map((m, i) =>
              m.figure.value === null ? null : (
                <g key={m.label} className="mb-ds__marker" {...sourceAttrs(m.figure)}>
                  <line x1={x(m.figure.value)} x2={x(m.figure.value)} y1={-4 + i * 14} y2={innerHeight} />
                  <text x={x(m.figure.value) + 5} y={4 + i * 14}>
                    {`${m.label} ${formatValue(m.figure.value, m.figure.unit)}`}
                  </text>
                </g>
              ),
            )}
            <AxisBottom
              scale={x}
              ticks={x.ticks(6)}
              format={fmtX}
              label={xLabel ?? UNIT_LABEL[xUnit]}
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}
