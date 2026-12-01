/*
  DayTimeline: the horizon day by day, with the headroom line at zero. Headroom above the line
  is filled teal, shortfall below it vermilion. Optional daily flows (inflows up in teal,
  outflows down in graphite), deadline markers and the day of the first missed payment.

  <DayTimeline title="Headroom through the horizon" reading="..."
    horizon={meta.horizon_days.value}
    headroom={[{ day: 1, figure }, ...]}
    flows={[{ day: 10, inflow: fig, outflow: fig }]}
    deadlines={[{ day: 10, label: "Term repo due" }]}
    failureDay={12} />

  Props
    horizon     number of business days on the x axis (from a dataset, never typed)
    headroom    { day, figure }[]  resources less obligations, USD millions; negative is shortfall
    flows       optional { day, inflow?, outflow? }[]  magnitudes in USD millions
    deadlines   optional { day, label }[]  contractual dates or the start of funding stress
    failureDay  optional day of the first missed payment (draws a vermilion mark and label)
    yLabel      default "USD millions"
    lineLabel   default "Payment line"
*/
import { useId } from "react";
import { scaleLinear } from "d3-scale";
import { area, curveStepAfter, line } from "d3-shape";
import type { Figure } from "../data/core";
import { DataTable } from "../ui/DataTable";
import { sourceAttrs } from "../ui/Num";
import { formatDay, formatValue } from "../ui/format";
import { AxisBottom, AxisLeft, HeadroomRule } from "./Axis";
import { ChartFrame } from "./ChartFrame";
import { StateKeys } from "./marks";

export type DayPoint = { day: number; figure: Figure };
export type DayFlow = { day: number; inflow?: Figure; outflow?: Figure };
export type Deadline = { day: number; label: string };

type Props = {
  title: string;
  reading: string;
  horizon: number;
  headroom: DayPoint[];
  flows?: DayFlow[];
  deadlines?: Deadline[];
  failureDay?: number;
  yLabel?: string;
  lineLabel?: string;
};

export function DayTimeline({ title, reading, horizon, headroom, flows = [], deadlines = [], failureDay, yLabel = "USD millions", lineLabel = "Payment line" }: Props) {
  const clip = useId().replace(/:/g, "");
  const pts = headroom.filter((p) => p.figure.value !== null);
  const vals = [
    ...pts.map((p) => p.figure.value as number),
    ...flows.map((f) => f.inflow?.value ?? 0),
    ...flows.map((f) => -(f.outflow?.value ?? 0)),
  ];
  const yMax = Math.max(1, ...vals);
  const yMin = Math.min(-1, ...vals);

  const rows = headroom.map((p) => {
    const f = flows.find((x) => x.day === p.day);
    return {
      key: String(p.day),
      day: formatDay(p.day),
      headroom: p.figure,
      inflow: f?.inflow ?? "",
      outflow: f?.outflow ?? "",
      deadline: deadlines.filter((d) => d.day === p.day).map((d) => d.label).join(", "),
    };
  });

  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={(w) => Math.min(440, Math.max(280, w * 0.38))}
      margin={{ top: 40, right: 16, bottom: 52, left: 64 }}
      minWidth={560}
      keys={<StateKeys states={flows.length ? ["free", "owed", "fail"] : ["free", "fail"]} labels={{ free: flows.length ? "Headroom and inflows" : "Headroom", owed: "Outflows", fail: "Shortfall" }} />}
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "day", header: "Business day" },
            { key: "headroom", header: "Headroom, USD millions", align: "right", num: { bare: true } },
            ...(flows.length
              ? [
                  { key: "inflow", header: "Inflows, USD millions", align: "right" as const, num: { bare: true } },
                  { key: "outflow", header: "Outflows, USD millions", align: "right" as const, num: { bare: true } },
                ]
              : []),
            { key: "deadline", header: "Deadline" },
          ]}
          rows={rows}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([1, horizon + 1]).range([0, innerWidth]);
        const y = scaleLinear().domain([yMin, yMax]).range([innerHeight, 0]).nice();
        const step = innerWidth / horizon;
        const extended = pts.length ? [...pts, { day: pts[pts.length - 1].day + 1, figure: pts[pts.length - 1].figure }] : [];
        const areaPath =
          area<DayPoint>()
            .x((p) => x(p.day))
            .y0(y(0))
            .y1((p) => y(p.figure.value as number))
            .curve(curveStepAfter)(extended) ?? "";
        const linePath =
          line<DayPoint>()
            .x((p) => x(p.day))
            .y((p) => y(p.figure.value as number))
            .curve(curveStepAfter)(extended) ?? "";
        const ticks = x.ticks(Math.min(horizon, 10)).filter((d) => d >= 1 && d <= horizon && Number.isInteger(d));
        return (
          <>
            <defs>
              <clipPath id={`${clip}-up`}>
                <rect x={0} y={0} width={innerWidth} height={Math.max(0, y(0))} />
              </clipPath>
              <clipPath id={`${clip}-down`}>
                <rect x={0} y={y(0)} width={innerWidth} height={Math.max(0, innerHeight - y(0))} />
              </clipPath>
            </defs>
            <AxisLeft
              scale={y}
              ticks={y.ticks(6)}
              format={(v) => formatValue(v, "usd_m", { bare: true, digits: 0 })}
              label={yLabel}
              innerWidth={innerWidth}
              innerHeight={innerHeight}
              grid
            />
            {deadlines.map((d, i) => (
              <g key={`${d.day}-${d.label}`} className="mb-tl__deadline">
                <line x1={x(d.day)} x2={x(d.day)} y1={-8 - (i % 2) * 14} y2={innerHeight} />
                <text x={x(d.day) + 4} y={-12 - (i % 2) * 14}>
                  {d.label}
                </text>
              </g>
            ))}
            {flows.map((f) => (
              <g key={f.day}>
                {f.inflow && f.inflow.value !== null && (
                  <rect
                    {...sourceAttrs(f.inflow)}
                    className="mb-tl__in"
                    x={x(f.day) + step * 0.3}
                    width={step * 0.4}
                    y={y(f.inflow.value)}
                    height={Math.max(0, y(0) - y(f.inflow.value))}
                  />
                )}
                {f.outflow && f.outflow.value !== null && (
                  <rect
                    {...sourceAttrs(f.outflow)}
                    className="mb-tl__out"
                    x={x(f.day) + step * 0.3}
                    width={step * 0.4}
                    y={y(0)}
                    height={Math.max(0, y(-f.outflow.value) - y(0))}
                  />
                )}
              </g>
            ))}
            <path className="mb-tl__area-up" d={areaPath} clipPath={`url(#${clip}-up)`} />
            <path className="mb-tl__area-down" d={areaPath} clipPath={`url(#${clip}-down)`} />
            <path className="mb-tl__line" d={linePath} />
            {pts.map((p) => (
              <rect
                key={p.day}
                {...sourceAttrs(p.figure)}
                className="mb-tl__hit"
                x={x(p.day)}
                width={step}
                y={0}
                height={innerHeight}
              >
                <title>{`${formatDay(p.day)}: headroom ${formatValue(p.figure.value as number, "usd_m")}`}</title>
              </rect>
            ))}
            <HeadroomRule y={y(0)} x2={innerWidth} label={lineLabel} />
            {failureDay !== undefined && (
              <g className="mb-tl__fail">
                <line x1={x(failureDay)} x2={x(failureDay)} y1={0} y2={innerHeight} />
                <text x={x(failureDay) - 6} y={innerHeight - 8} textAnchor="end">
                  {`Payment missed, ${formatDay(failureDay).toLowerCase()}`}
                </text>
              </g>
            )}
            <AxisBottom
              scale={Object.assign((d: number) => x(d) + step / 2, { ticks: x.ticks, range: x.range })}
              ticks={ticks}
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
