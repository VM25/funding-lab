/*
  Local chart: paired change in failure incidence (other policy minus base policy, same
  trials) with the 95% interval, on an axis centred on no change. Values are stored as
  fractions with unit "pp"; see PpNum.tsx. Row labels sit above each interval so the chart
  fits narrow screens without a label column.
*/
import { scaleLinear } from "d3-scale";
import type { Figure } from "../../data/core";
import { AxisBottom, ChartFrame, PolicyMarker } from "../../charts";
import { DataTable, exactDecimals, figureText, formatPp, sourceAttrs, type FormatOptions, type PolicyKey } from "../../ui";
import { PpNum, ppRange, ppText, toPoints } from "./PpNum";

export type ChangeRow = { key: string; label: string; policy?: PolicyKey; figure: Figure; extra?: Record<string, unknown> };

type Props = {
  title: string;
  reading: string;
  rows: ChangeRow[];
  extraColumns?: { key: string; header: string; num?: FormatOptions & { interval?: boolean } }[];
};

const ROW = 50;
const MARGIN = { top: 6, right: 12, bottom: 70, left: 12 };

export function ChangePlot({ title, reading, rows, extraColumns = [] }: Props) {
  const ends = rows.flatMap((r) => [r.figure.value, r.figure.lower, r.figure.upper]).filter((v): v is number => typeof v === "number");
  const span = Math.max(0.0005, ...ends.map((v) => Math.abs(v))) * 1.08;

  return (
    <ChartFrame
      title={title}
      reading={reading}
      margin={MARGIN}
      height={rows.length * ROW + MARGIN.top + MARGIN.bottom}
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "label", header: "Comparison" },
            { key: "change", header: "Change in failure incidence", align: "right", render: (r) => <PpNum figure={r.figure as Figure} /> },
            { key: "interval", header: "95% interval", align: "right", render: (r) => <span {...sourceAttrs(r.figure as Figure, "interval")}>{ppRange(r.figure as Figure)}</span> },
            ...extraColumns.map((c) => ({ key: c.key, header: c.header, align: "right" as const, num: c.num })),
          ]}
          rows={rows.map((r) => ({ key: r.key, label: r.label, figure: r.figure, change: "", interval: "", ...r.extra }))}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([toPoints(-span), toPoints(span)]).range([0, innerWidth]).nice();
        const ticks = x.ticks(innerWidth < 420 ? 4 : 7);
        return (
          <>
            {ticks.map((t) => (
              <line key={t} className={t === 0 ? "collateral__zero" : "mb-ax__grid"} x1={x(t)} x2={x(t)} y1={0} y2={innerHeight} />
            ))}
            {rows.map((r, i) => {
              const f = r.figure;
              const y0 = i * ROW;
              const cy = y0 + 32;
              const ok = f.status === "computed" && f.value !== null;
              return (
                <g key={r.key} {...sourceAttrs(f)} role="img" aria-label={`${r.label}: ${ok ? `${ppText(f)}, 95% interval ${ppRange(f)}` : figureText(f)}`}>
                  <text className="collateral__rowlabel" x={0} y={y0 + 13}>
                    {r.label}
                  </text>
                  <text className="collateral__rowvalue" x={innerWidth} y={y0 + 13} textAnchor="end">
                    {ok ? ppText(f) : figureText(f)}
                  </text>
                  {ok && f.lower !== undefined && f.upper !== undefined && (
                    <>
                      <line className="collateral__ci" x1={x(toPoints(f.lower))} x2={x(toPoints(f.upper))} y1={cy} y2={cy} />
                      <line className="collateral__ci" x1={x(toPoints(f.lower))} x2={x(toPoints(f.lower))} y1={cy - 6} y2={cy + 6} />
                      <line className="collateral__ci" x1={x(toPoints(f.upper))} x2={x(toPoints(f.upper))} y1={cy - 6} y2={cy + 6} />
                    </>
                  )}
                  {ok &&
                    (r.policy ? (
                      <PolicyMarker policy={r.policy} x={x(toPoints(f.value as number))} y={cy} size={11} />
                    ) : (
                      <circle cx={x(toPoints(f.value as number))} cy={cy} r={5} fill="var(--ink)" />
                    ))}
                </g>
              );
            })}
            <text className="collateral__dir" x={x(0) - 6} y={innerHeight + 62} textAnchor="end">
              Fewer failures
            </text>
            <text className="collateral__dir" x={x(0) + 6} y={innerHeight + 62}>
              More failures
            </text>
            <AxisBottom
              scale={x}
              ticks={ticks}
              format={(v) => formatPp(v, exactDecimals(v, 2)).replace(" pp", "")}
              label="Change, percentage points"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}
