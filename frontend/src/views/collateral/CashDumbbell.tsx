/*
  Local chart: free cash at the day-30 close, gross and net of financing newly accepted on
  the last day, per policy. Gross is a tall tick, net is the policy marker, joined by a line,
  so the gap between them is the last-day borrowing. Intervals are drawn where published.
*/
import { scaleLinear } from "d3-scale";
import type { Figure } from "../../data/core";
import { AxisBottom, ChartFrame, MarkerPath, POLICY_STYLE, PolicyMarker } from "../../charts";
import { DataTable, figureText, formatUsdM, formatValue, sourceAttrs, type PolicyKey } from "../../ui";

export type CashRow = { key: string; label: string; policy?: PolicyKey; gross: Figure; net: Figure; cost?: Figure };

type Props = { title: string; reading: string; rows: CashRow[]; axisLabel: string; level?: 3 | 4 };

const ROW = 54;
const MARGIN = { top: 6, right: 12, bottom: 52, left: 12 };
const ok = (f: Figure) => f.status === "computed" && f.value !== null;

export function CashDumbbell({ title, reading, rows, axisLabel, level = 3 }: Props) {
  const ends = rows.flatMap((r) => [r.gross, r.net].flatMap((f) => [f.value, f.upper])).filter((v): v is number => typeof v === "number");
  const max = Math.max(1, ...ends) * 1.04;
  const hasCost = rows.some((r) => r.cost);

  return (
    <ChartFrame
      title={title}
      reading={reading}
      level={level}
      margin={MARGIN}
      height={rows.length * ROW + MARGIN.top + MARGIN.bottom}
      keys={
        <span className="mb-keys">
          <span className="mb-key">
            <svg width={10} height={16} aria-hidden="true" focusable="false">
              <line x1={5} x2={5} y1={1} y2={15} stroke="var(--ink)" strokeWidth={2.5} />
            </svg>
            Gross
          </span>
          <span className="mb-key">
            <svg width={14} height={14} aria-hidden="true" focusable="false">
              <MarkerPath shape="circle" x={7} y={7} size={10} color="var(--ink)" />
            </svg>
            Net of last-day financing (policy marker)
          </span>
        </span>
      }
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "label", header: "Policy" },
            { key: "gross", header: "Gross, USD millions", align: "right", num: { bare: true, interval: true } },
            { key: "net", header: "Net, USD millions", align: "right", num: { bare: true, interval: true } },
            {
              key: "trials",
              header: "Trials",
              align: "right",
              render: (r) => {
                const f = r.net as Figure;
                return f.trials !== undefined ? <span {...sourceAttrs(f)}>{formatValue(f.trials, "count")}</span> : "";
              },
            },
            ...(hasCost ? [{ key: "cost", header: "Mean cost, USD millions", align: "right" as const, num: { bare: true } }] : []),
          ]}
          rows={rows.map((r) => ({ ...r, trials: "" }))}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([0, max]).range([0, innerWidth]).nice();
        const ticks = x.ticks(innerWidth < 420 ? 4 : 7);
        return (
          <>
            {ticks.map((t) => (
              <line key={t} className="mb-ax__grid" x1={x(t)} x2={x(t)} y1={0} y2={innerHeight} />
            ))}
            {rows.map((r, i) => {
              const y0 = i * ROW;
              const cy = y0 + 34;
              const color = r.policy ? POLICY_STYLE[r.policy].color : "var(--ink)";
              const both = ok(r.gross) && ok(r.net);
              const text = both
                ? `Net ${formatUsdM(r.net.value as number)}, gross ${formatUsdM(r.gross.value as number)}`
                : figureText(ok(r.net) ? r.gross : r.net);
              return (
                <g key={r.key} aria-label={`${r.label}: net ${figureText(r.net, { interval: true })}; gross ${figureText(r.gross, { interval: true })}`}>
                  <text className="collateral__rowlabel" x={0} y={y0 + 13}>
                    {r.label}
                  </text>
                  <text className="collateral__rowvalue" x={innerWidth} y={y0 + 13} textAnchor="end">
                    {text}
                  </text>
                  {both && (
                    <>
                      <line x1={x(r.net.value as number)} x2={x(r.gross.value as number)} y1={cy} y2={cy} stroke={color} strokeWidth={1.5} />
                      {r.gross.lower !== undefined && r.gross.upper !== undefined && (
                        <line className="collateral__ci-soft" x1={x(r.gross.lower)} x2={x(r.gross.upper)} y1={cy - 11} y2={cy - 11} stroke={color} />
                      )}
                      {r.net.lower !== undefined && r.net.upper !== undefined && (
                        <line className="collateral__ci-soft" x1={x(r.net.lower)} x2={x(r.net.upper)} y1={cy + 11} y2={cy + 11} stroke={color} />
                      )}
                      <g {...sourceAttrs(r.gross)}>
                        <line x1={x(r.gross.value as number)} x2={x(r.gross.value as number)} y1={cy - 8} y2={cy + 8} stroke={color} strokeWidth={2.5} />
                      </g>
                      <g {...sourceAttrs(r.net)}>
                        {r.policy ? (
                          <PolicyMarker policy={r.policy} x={x(r.net.value as number)} y={cy} size={11} />
                        ) : (
                          <MarkerPath shape="circle" x={x(r.net.value as number)} y={cy} size={11} color={color} />
                        )}
                      </g>
                    </>
                  )}
                </g>
              );
            })}
            <AxisBottom
              scale={x}
              ticks={ticks}
              format={(v) => formatValue(v, "usd_m", { bare: true, digits: 0 })}
              label={axisLabel}
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}
