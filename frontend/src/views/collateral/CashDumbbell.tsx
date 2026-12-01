/*
  Local chart: free cash at the day-30 close, gross and net of financing newly accepted on
  the last day, per policy. Gross is a tall tick, net is the policy marker, joined by a line,
  so the gap between them is the last-day borrowing. Intervals are drawn where published.
*/
import { scaleLinear } from "d3-scale";
import type { Figure } from "../../data/core";
import { AxisBottom, ChartFrame, MarkerPath, POLICY_STYLE, PolicyMarker } from "../../charts";
import { DataTable, Num, figureText, formatUsdM, formatValue, sourceAttrs, type PolicyKey } from "../../ui";

/** trials: the published count the net mean is taken over, as a figure of its own. */
export type CashRow = { key: string; label: string; policy?: PolicyKey; gross: Figure; net: Figure; cost?: Figure; trials?: Figure };

type Props = { title: string; reading: string; rows: CashRow[]; axisLabel: string; level?: 3 | 4 };

const ROW = 54;
const MARGIN = { top: 6, right: 12, bottom: 52, left: 12 };
const ok = (f: Figure) => f.status === "computed" && f.value !== null;
/* Extra height when the value moves to a second line under the row label */
const STACK = 14;

/** Rough rendered width of the row label and value side by side, 12.5px condensed text. */
const sideBySide = (r: CashRow) => (r.label.length + valueText(r).length) * 6.4 + 24;

function valueText(r: CashRow): string {
  return ok(r.gross) && ok(r.net)
    ? `Net ${formatUsdM(r.net.value as number)}, gross ${formatUsdM(r.gross.value as number)}`
    : figureText(ok(r.net) ? r.gross : r.net);
}

export function CashDumbbell({ title, reading, rows, axisLabel, level = 3 }: Props) {
  const ends = rows.flatMap((r) => [r.gross, r.net].flatMap((f) => [f.value, f.upper])).filter((v): v is number => typeof v === "number");
  const max = Math.max(1, ...ends) * 1.04;
  const hasCost = rows.some((r) => r.cost);
  const needed = Math.max(0, ...rows.map(sideBySide));
  const step = (innerWidth: number) => (innerWidth < needed ? ROW + STACK : ROW);

  return (
    <ChartFrame
      title={title}
      reading={reading}
      level={level}
      margin={MARGIN}
      height={(w) => rows.length * step(w - MARGIN.left - MARGIN.right) + MARGIN.top + MARGIN.bottom}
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
              render: (r) => (r.trials ? <Num figure={r.trials as Figure} /> : ""),
            },
            ...(hasCost ? [{ key: "cost", header: "Mean cost, USD millions", align: "right" as const, num: { bare: true } }] : []),
          ]}
          rows={rows}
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
              const stacked = innerWidth < needed;
              const y0 = i * step(innerWidth);
              const valueY = stacked ? y0 + 13 + STACK : y0 + 13;
              const cy = y0 + 34 + (stacked ? STACK : 0);
              const color = r.policy ? POLICY_STYLE[r.policy].color : "var(--ink)";
              const both = ok(r.gross) && ok(r.net);
              const shown = ok(r.net) ? r.gross : r.net;
              return (
                <g key={r.key} role="img" aria-label={`${r.label}: net ${figureText(r.net, { interval: true })}; gross ${figureText(r.gross, { interval: true })}`}>
                  <text className="collateral__rowlabel" x={0} y={y0 + 13}>
                    {r.label}
                  </text>
                  <text className="collateral__rowvalue" x={stacked ? 0 : innerWidth} y={valueY} textAnchor={stacked ? "start" : "end"}>
                    {both ? (
                      <>
                        Net <tspan {...sourceAttrs(r.net)}>{formatUsdM(r.net.value as number)}</tspan>, gross{" "}
                        <tspan {...sourceAttrs(r.gross)}>{formatUsdM(r.gross.value as number)}</tspan>
                      </>
                    ) : (
                      <tspan {...sourceAttrs(shown)}>{figureText(shown)}</tspan>
                    )}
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
