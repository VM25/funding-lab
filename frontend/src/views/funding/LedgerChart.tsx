/*
  Ledger chart: the 30 business days of one flat-market case on the headroom line.
  Free cash after each day's settlements stands above the line (teal); obligations due that day
  hang below it (graphite; hatched when delivered in securities); the unmet part of a missed
  obligation is vermilion. A column marks the selected day. Built on the shared ChartFrame.
*/
import { scaleLinear } from "d3-scale";
import type { Figure } from "../../data/core";
import { AxisBottom, AxisLeft, ChartFrame, HeadroomRule, StateKeys } from "../../charts";
import { DataTable, Num, figureText, formatDay, formatValue, sourceAttrs } from "../../ui";
import { amountDigits } from "./DayPanel";
import { drawsOnResources, type LedgerDay } from "./model";

export type Marker = { day: number; label: string };

type Props = {
  title: string;
  reading: string;
  horizon: number;
  days: LedgerDay[];
  markers: Marker[];
  failure?: { day: number; unmet: Figure; label: string };
  selectedDay: number;
  onSelect: (day: number) => void;
};

const MIN_H = 1.5;

export function LedgerChart({ title, reading, horizon, days, markers, failure, selectedDay, onSelect }: Props) {
  const lastDay = days.length ? days[days.length - 1].day : 0;

  const above = days.map((d) => Math.max(0, d.freeCash.value ?? 0));
  const below = days.map((d) =>
    d.obligations.filter(drawsOnResources).reduce((s, o) => s + (o.amount.value ?? 0), 0),
  );
  const yMax = Math.max(1, ...above) * 1.1;
  const yMin = -Math.max(1, ...below) * 1.1;

  const rows = days.map((d) => ({
    key: String(d.day),
    day: formatDay(d.day),
    free: d.freeCash,
    headroom: d.headroom,
    due: d.obligations.filter(drawsOnResources),
  }));

  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={(w) => Math.min(460, Math.max(320, w * 0.4))}
      margin={{ top: 56, right: 20, bottom: 52, left: 64 }}
      minWidth={640}
      level={2}
      keys={
        <span className="funding__keys">
          <StateKeys
            states={["free", "owed", "fail"]}
            labels={{ free: "Free cash after the day's settlements", owed: "Obligations due, paid in cash", fail: "Unmet at the deadline" }}
          />
          <span className="mb-key">
            <span className="funding__swatch-sec" aria-hidden="true" />
            Obligations delivered in securities
          </span>
          <span className="mb-key">
            <span className="funding__swatch-unpaid" aria-hidden="true" />
            Due after the missed payment, not paid
          </span>
        </span>
      }
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "day", header: "Business day" },
            { key: "free", header: "Free cash, USD millions", align: "right", num: { bare: true } },
            { key: "headroom", header: "Headroom, USD millions", align: "right", num: { bare: true } },
            {
              key: "due",
              header: "Obligations due",
              render: (r) =>
                r.due.length === 0 ? (
                  "None"
                ) : (
                  <span className="funding__cell-list">
                    {r.due.map((o) => (
                      <span key={o.key}>
                        {o.kind.label}, {o.counterparty.label}: <Num figure={o.amount} digits={amountDigits(o.amount)} />
                        {o.status ? `, ${o.status.label.toLowerCase()}` : ""}
                      </span>
                    ))}
                  </span>
                ),
            },
          ]}
          rows={rows}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const step = innerWidth / horizon;
        const x = (day: number) => (day - 1) * step;
        const y = scaleLinear().domain([yMin, yMax]).range([innerHeight, 0]).nice();
        const y0 = y(0);
        const barW = Math.max(3, step * 0.64);
        const pad = (step - barW) / 2;
        const ticks = [1, ...Array.from({ length: Math.floor(horizon / 5) }, (_, i) => (i + 1) * 5)].filter((d) => d <= horizon);
        const h = (v: number) => (v > 0 ? Math.max(MIN_H, y(0) - y(v)) : 0);
        return (
          <>
            <defs>
              <pattern id="funding-hatch-owed" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <rect width="5" height="5" fill="var(--ground)" />
                <rect width="2" height="5" fill="var(--state-owed)" />
              </pattern>
            </defs>
            <AxisLeft
              scale={y}
              ticks={y.ticks(6)}
              format={(v) => formatValue(v, "usd_m", { bare: true, digits: 0 })}
              label="USD millions"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
              grid
            />
            {/* selected day column, behind the marks */}
            <rect
              className="funding__selcol"
              x={x(selectedDay)}
              y={-8}
              width={step}
              height={innerHeight + 8}
            />
            {lastDay < horizon && (
              <g className="funding__after">
                <rect x={x(lastDay + 1)} y={0} width={innerWidth - x(lastDay + 1)} height={innerHeight} />
                <text x={x(lastDay + 1) + 10} y={y0 - 14}>
                  No ledger after the missed payment
                </text>
              </g>
            )}
            {markers.map((m, i) => (
              <g key={`${m.day}-${m.label}`} className="funding__marker">
                <line x1={x(m.day)} x2={x(m.day)} y1={-30 + (i % 2) * 16} y2={innerHeight} />
                <text x={x(m.day) + 4} y={-34 + (i % 2) * 16}>
                  {m.label}
                </text>
              </g>
            ))}
            {days.map((d, i) => {
              const fc = d.freeCash.value ?? 0;
              let cursor = y0;
              return (
                <g key={d.day} className={d.day === selectedDay ? "funding__day is-selected" : "funding__day"}>
                  {fc > 0 && (
                    <rect {...sourceAttrs(d.freeCash)} className="funding__free" x={x(d.day) + pad} width={barW} y={y0 - h(fc)} height={h(fc)} />
                  )}
                  {d.obligations.filter(drawsOnResources).map((o) => {
                    const v = o.amount.value ?? 0;
                    const total = h(v);
                    const top = cursor;
                    cursor += total;
                    const status = o.status?.key;
                    if (status === "failed" && failure) {
                      const unmet = Math.min(v, failure.unmet.value ?? 0);
                      const unmetH = Math.min(total, Math.max(MIN_H, y(0) - y(unmet)));
                      return (
                        <g key={o.key}>
                          <rect {...sourceAttrs(o.amount)} className="funding__owed" x={x(d.day) + pad} width={barW} y={top} height={Math.max(0, total - unmetH)} />
                          <rect {...sourceAttrs(failure.unmet)} className="funding__unmet" x={x(d.day) + pad} width={barW} y={top + total - unmetH} height={unmetH} />
                        </g>
                      );
                    }
                    const cls =
                      status === "unpaid" || status === "overdue"
                        ? "funding__unpaid"
                        : o.form?.key === "securities"
                          ? "funding__sec"
                          : "funding__owed";
                    return <rect key={o.key} {...sourceAttrs(o.amount)} className={cls} x={x(d.day) + pad} width={barW} y={top} height={total} />;
                  })}
                  <rect className="funding__hit" x={x(d.day)} width={step} y={-8} height={innerHeight + 8} onClick={() => onSelect(d.day)}>
                    <title>{`${formatDay(d.day)}: select to show free cash${below[i] > 0 ? " and obligations due" : ""}`}</title>
                  </rect>
                </g>
              );
            })}
            <HeadroomRule y={y0} x2={innerWidth} />
            {failure && (
              <g className="funding__fail">
                <line x1={x(failure.day) + step / 2} x2={x(failure.day) + step / 2} y1={0} y2={innerHeight} />
                <text
                  x={x(failure.day) + step / 2 + (failure.day > horizon * 0.6 ? -8 : 8)}
                  y={innerHeight - 10}
                  textAnchor={failure.day > horizon * 0.6 ? "end" : "start"}
                >
                  {failure.label}, <tspan {...sourceAttrs(failure.unmet)}>{figureText(failure.unmet)}</tspan> unmet
                </text>
              </g>
            )}
            <AxisBottom
              scale={Object.assign((d: number) => x(d) + step / 2, { ticks: () => ticks, range: () => [0, innerWidth] })}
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
