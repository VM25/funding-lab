/*
  Local chart: funding points at which each policy misses a payment with no market move,
  as exact counts out of all funding points. Failure is vermilion; the axis runs to the
  number of funding points, so the unfilled remainder is the points that survive.
*/
import { scaleLinear } from "d3-scale";
import type { Figure } from "../../data/core";
import { AxisBottom, ChartFrame, PolicyMarker } from "../../charts";
import { DataTable, figureText, formatOutOf, formatValue, sourceAttrs, type PolicyKey } from "../../ui";

export type FlatRow = { key: string; label: string; policy?: PolicyKey; points: Figure; failing: Figure; numerical: Figure };

type Props = { title: string; reading: string; rows: FlatRow[] };

const ROW = 46;
const BAR = 16;
const MARGIN = { top: 6, right: 12, bottom: 52, left: 12 };
const negligible = (n: number) => (n === 1 ? "Negligible failure" : "Negligible failures");
const v = (f: Figure) => (f.status === "computed" && f.value !== null ? f.value : 0);

export function FlatBars({ title, reading, rows }: Props) {
  const total = Math.max(1, ...rows.map((r) => v(r.points)));
  const label = (r: FlatRow) => {
    const base = r.failing.status === "computed" ? formatOutOf(v(r.failing), v(r.points)) : figureText(r.failing);
    return v(r.numerical) > 0 ? `${base}, ${formatValue(v(r.numerical), "count")} ${negligible(v(r.numerical))}` : base;
  };
  /* The same reading as label(), each number tagged with its own figure */
  const tagged = (r: FlatRow) =>
    r.failing.status === "computed" ? (
      <>
        <tspan {...sourceAttrs(r.failing)}>{formatValue(v(r.failing), "count")}</tspan> of{" "}
        <tspan {...sourceAttrs(r.points)}>{formatValue(v(r.points), "count")}</tspan>
        {v(r.numerical) > 0 && (
          <>
            , <tspan {...sourceAttrs(r.numerical)}>{formatValue(v(r.numerical), "count")}</tspan> {negligible(v(r.numerical))}
          </>
        )}
      </>
    ) : (
      <tspan {...sourceAttrs(r.failing)}>{figureText(r.failing)}</tspan>
    );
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
            { key: "label", header: "Policy" },
            { key: "failing", header: "Funding points with a missed payment", align: "right" },
            { key: "numerical", header: "Of which Negligible failures, below one US dollar", align: "right" },
            { key: "points", header: "Funding points", align: "right" },
          ]}
          rows={rows}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([0, total]).range([0, innerWidth]);
        const ticks = x.ticks(innerWidth < 420 ? 4 : 8);
        return (
          <>
            {ticks.map((t) => (
              <line key={t} className="mb-ax__grid" x1={x(t)} x2={x(t)} y1={0} y2={innerHeight} />
            ))}
            {rows.map((r, i) => {
              const y0 = i * ROW;
              return (
                <g key={r.key} {...sourceAttrs(r.failing)} role="img" aria-label={`${r.label}: ${label(r)}`}>
                  {r.policy && <PolicyMarker policy={r.policy} x={5} y={y0 + 9} size={9} />}
                  <text className="collateral__rowlabel" x={r.policy ? 16 : 0} y={y0 + 13}>
                    {r.label}
                  </text>
                  <text className="collateral__rowvalue" x={innerWidth} y={y0 + 13} textAnchor="end">
                    {tagged(r)}
                  </text>
                  <rect className="collateral__track" x={0.5} y={y0 + 20.5} width={Math.max(0, x(v(r.points)) - 1)} height={BAR - 1} />
                  <rect className="collateral__flatfail" data-motion="move" x={0} y={y0 + 20} width={x(v(r.failing))} height={BAR} />
                </g>
              );
            })}
            <AxisBottom
              scale={x}
              ticks={ticks}
              format={(t) => formatValue(t, "count")}
              label="Funding points, count"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}
