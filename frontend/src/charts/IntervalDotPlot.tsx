/*
  IntervalDotPlot: one row per policy (or case), a marker at the estimate and a line across
  its interval. "No failure observed" draws an outlined marker at zero and a dashed line to the
  one-sided upper bound. "Not computed" draws an outlined empty row. Values are labelled in a
  right-hand column, so no legend is needed.

  <IntervalDotPlot title="Failure incidence by policy" reading="..."
    rows={[{ key: "waterfall", label: "Waterfall", policy: "waterfall", figure }]}
    xLabel="Failure incidence, % of trials" />

  Props
    rows       { key, label, policy?, figure }[]  figure.unit decides formatting ("share" typical)
    title, reading   as ChartFrame
    xLabel     axis title with unit (default from the unit)
    xMax       fix the axis maximum (same unit as figures); default fits the largest upper bound
    scale      "linear" | "sqrt" (default "linear"; sqrt keeps small incidences visible beside large ones)
    count      show "23 of 8,000" beside each value (default true)
    digits     formatting override
    table      include the data-table toggle (default true)
*/
import { scaleLinear, scaleSqrt } from "d3-scale";
import type { Figure } from "../data/core";
import { DataTable } from "../ui/DataTable";
import { figureText, sourceAttrs } from "../ui/Num";
import { formatOutOf, formatRange, formatValue, UNIT_LABEL, shareDigits } from "../ui/format";
import type { PolicyKey } from "../ui/labels";
import { AxisBottom } from "./Axis";
import { ChartFrame } from "./ChartFrame";
import { MarkerPath, PolicyMarker } from "./marks";
import { POLICY_STYLE } from "./series";

export type IntervalRow = { key: string; label: string; policy?: PolicyKey; figure: Figure };

type Props = {
  title: string;
  reading: string;
  rows: IntervalRow[];
  xLabel?: string;
  xMax?: number;
  scale?: "linear" | "sqrt";
  count?: boolean;
  digits?: number;
  table?: boolean;
};

const ROW = 46;

export function IntervalDotPlot({ title, reading, rows, xLabel, xMax, scale = "linear", count = true, digits, table = true }: Props) {
  const unit = rows.find((r) => r.figure.value !== null || r.figure.upper !== undefined)?.figure.unit ?? "share";
  const maxSeen = Math.max(
    0,
    ...rows.map((r) => Math.max(r.figure.upper ?? 0, r.figure.value ?? 0)),
  );
  const domainMax = xMax ?? (maxSeen > 0 ? maxSeen * 1.06 : 1);
  const tickFormat = (v: number) =>
    unit === "share" || unit === "rate" ? formatValue(v, unit, { digits: v === 0 ? 0 : shareDigits(v) }) : formatValue(v, unit, { digits, bare: true });

  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={rows.length * ROW + 72}
      margin={{ top: 12, right: count ? 200 : 140, bottom: 56, left: 132 }}
      minWidth={520}
      table={
        table ? (
          <DataTable
            caption={title}
            hideCaption
            rowKey="key"
            columns={[
              { key: "label", header: "Case" },
              { key: "figure", header: "Estimate", align: "right", num: { digits } },
              {
                key: "count",
                header: "Failures",
                align: "right",
                render: (r) =>
                  r.figure.trials !== undefined ? formatOutOf(r.figure.events ?? 0, r.figure.trials) : "",
              },
              {
                key: "interval",
                header: "95% interval or bound",
                align: "right",
                render: (r) =>
                  r.figure.status === "no_failure_observed" && r.figure.upper !== undefined
                    ? `upper bound ${formatValue(r.figure.upper, r.figure.unit, { digits })}`
                    : r.figure.lower !== undefined && r.figure.upper !== undefined
                      ? formatRange(r.figure.lower, r.figure.upper, r.figure.unit, { digits })
                      : "",
              },
            ]}
            rows={rows.map((r) => ({ ...r, count: "", interval: "" }))}
          />
        ) : undefined
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = (scale === "sqrt" ? scaleSqrt() : scaleLinear()).domain([0, domainMax]).range([0, innerWidth]).nice();
        return (
          <>
            {x.ticks(5).map((t) => (
              <line key={t} className="mb-ax__grid" x1={x(t)} x2={x(t)} y1={0} y2={innerHeight} />
            ))}
            {rows.map((r, i) => {
              const cy = i * ROW + ROW / 2;
              const f = r.figure;
              const color = r.policy ? POLICY_STYLE[r.policy].color : "var(--ink)";
              const marker = r.policy ? (
                <PolicyMarker policy={r.policy} x={x(f.value ?? 0)} y={cy} size={11} />
              ) : (
                <MarkerPath shape="circle" x={x(f.value ?? 0)} y={cy} size={11} color={color} />
              );
              const valueText =
                f.status === "computed" && f.value !== null ? formatValue(f.value, f.unit, { digits }) : figureText(f, { digits }).split(", ")[0];
              const countText = f.status === "computed" && count && f.trials !== undefined ? formatOutOf(f.events ?? 0, f.trials) : "";
              return (
                <g key={r.key} className="mb-idp__row" {...sourceAttrs(f)} aria-label={`${r.label}: ${figureText(f, { interval: true, count, digits })}`}>
                  <text className="mb-idp__label" x={-14} y={cy} dy="0.32em" textAnchor="end">
                    {r.label}
                  </text>
                  {f.status === "not_computed" || (f.status === "computed" && f.value === null) ? (
                    <rect className="mb-idp__none" x={0} y={cy - 12} width={innerWidth} height={24} />
                  ) : f.status === "no_failure_observed" ? (
                    <>
                      {f.upper !== undefined && (
                        <>
                          <line className="mb-idp__bound" x1={x(0)} x2={x(f.upper)} y1={cy} y2={cy} stroke={color} />
                          <line x1={x(f.upper)} x2={x(f.upper)} y1={cy - 7} y2={cy + 7} stroke={color} strokeWidth={2} />
                        </>
                      )}
                      <MarkerPath shape="ring" x={x(0)} y={cy} size={12} color={color} />
                    </>
                  ) : f.status === "computed" ? (
                    <>
                      {f.lower !== undefined && f.upper !== undefined && (
                        <>
                          <line x1={x(f.lower)} x2={x(f.upper)} y1={cy} y2={cy} stroke={color} strokeWidth={2.5} />
                          <line x1={x(f.lower)} x2={x(f.lower)} y1={cy - 6} y2={cy + 6} stroke={color} strokeWidth={2} />
                          <line x1={x(f.upper)} x2={x(f.upper)} y1={cy - 6} y2={cy + 6} stroke={color} strokeWidth={2} />
                        </>
                      )}
                      {marker}
                    </>
                  ) : null}
                  <text
                    className={`mb-idp__value${f.status === "computed" ? "" : " is-word"}`}
                    x={innerWidth + 16}
                    y={cy}
                    dy="0.32em"
                  >
                    {f.status === "not_computed" ? "Not computed" : valueText}
                    {countText && (
                      <tspan className="mb-idp__count" dx={8}>
                        {countText}
                      </tspan>
                    )}
                  </text>
                </g>
              );
            })}
            <AxisBottom
              scale={x}
              ticks={x.ticks(5)}
              format={tickFormat}
              label={xLabel ?? UNIT_LABEL[unit]}
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}
