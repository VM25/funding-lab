/*
  Repo principal falling due on each business day of the horizon (local to the overview).
  Bars hang below the payment line: the overnight tranche every day (the lender decides each
  morning whether to renew), each term tranche on its maturity day. A dashed rule marks the
  day funding stress starts in the stressed funding regimes.
*/
import { scaleBand, scaleLinear } from "d3-scale";
import { AxisLeft, ChartFrame, HeadroomRule, STATE_FILL } from "../../charts";
import type { Figure } from "../../data/core";
import type { RepoTranche } from "../../data/institution";
import { DataTable, figureText, formatDay, formatValue, sourceAttrs } from "../../ui";

type Props = {
  title: string;
  reading: string;
  horizon: Figure;
  stressStart: Figure;
  tranches: RepoTranche[];
};

export function RepoSchedule({ title, reading, horizon, stressStart, tranches }: Props) {
  const days = Array.from({ length: Math.max(0, horizon.value ?? 0) }, (_, i) => i + 1);
  const overnight = tranches.filter((t) => t.maturity_day === null);
  const term = tranches.filter((t) => t.maturity_day !== null);
  const dueOn = (d: number) => [...overnight, ...term.filter((t) => t.maturity_day?.value === d)];
  const maxDue = Math.max(1, ...days.map((d) => dueOn(d).reduce((a, t) => a + Math.abs(t.principal.value ?? 0), 0)));

  const rows = tranches.map((t) => ({
    key: t.key,
    tranche: t.label,
    due: t.maturity_day ? formatDay(t.maturity_day.value ?? 0) : "Each business day unless renewed",
    figure: t.principal,
  }));

  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={300}
      margin={{ top: 20, right: 12, bottom: 48, left: 68 }}
      minWidth={600}
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "tranche", header: "Repo tranche" },
            { key: "due", header: "Falls due" },
            { key: "figure", header: "Principal, USD millions", align: "right", num: { bare: true } },
          ]}
          rows={rows}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleBand<number>().domain(days).range([0, innerWidth]).paddingInner(0.28);
        const y = scaleLinear().domain([0, maxDue]).range([0, innerHeight]).nice();
        const s = stressStart.value ?? 0;
        const sx = (x(s) ?? 0) - (x.step() - x.bandwidth()) / 2;
        const labelDays = days.filter((d) => d === 1 || d % 5 === 0);
        return (
          <>
            <AxisLeft
              scale={y}
              ticks={y.ticks(4)}
              format={(v) => formatValue(v, "usd_m", { bare: true, digits: 0 })}
              label="USD millions due"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
              grid
            />
            {s > 0 && (
              <g className="overview-rs__stress" {...sourceAttrs(stressStart)}>
                <line x1={sx} x2={sx} y1={-16} y2={innerHeight} />
                <text x={sx + 6} y={innerHeight - 8}>
                  {`Stressed funding starts, ${formatDay(s)}`}
                </text>
              </g>
            )}
            {days.map((d) => {
              let run = 0;
              return (
                <g key={d}>
                  {dueOn(d).map((t) => {
                    const v = Math.abs(t.principal.value ?? 0);
                    const y0 = y(run);
                    run += v;
                    const h = y(run) - y0;
                    const isTerm = t.maturity_day !== null;
                    return (
                      <g key={t.key} {...sourceAttrs(t.principal)} aria-label={`${formatDay(d)}, ${t.label}: ${figureText(t.principal)}`}>
                        <rect
                          className={`overview-rs__bar${isTerm ? " is-term" : ""}`}
                          x={x(d) ?? 0}
                          y={y0}
                          width={x.bandwidth()}
                          height={Math.max(0, h)}
                          fill={STATE_FILL.owed}
                        />
                        {isTerm && h >= 18 && (
                          <text className="overview-rs__val" x={(x(d) ?? 0) + x.bandwidth() / 2} y={y(run) - 6} textAnchor="middle">
                            {formatValue(v, "usd_m", { bare: true, digits: 0 })}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </g>
              );
            })}
            <HeadroomRule y={0} x2={innerWidth} />
            {labelDays.map((d) => (
              <text key={d} className="mb-ax__text" x={(x(d) ?? 0) + x.bandwidth() / 2} y={innerHeight + 16} textAnchor="middle">
                {d}
              </text>
            ))}
            <text className="mb-ax__label" x={0} y={innerHeight + 40}>
              Business day
            </text>
          </>
        );
      }}
    </ChartFrame>
  );
}
