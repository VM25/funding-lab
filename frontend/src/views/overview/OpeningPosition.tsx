/*
  Opening position drawn on the payment line (local to the overview).
  One horizontal bar of resources sits on the line: free resources solid teal, pledged ones
  hatched. Repo principal owed hangs below the line in graphite. Both bars share one scale in
  USD millions, so the gap between them reads as the opening margin of resources over debt.
  A local chart because the shared ResourceBars stacks vertically and cannot label the small
  pledged pieces of a single fund.
*/
import { scaleLinear } from "d3-scale";
import { AxisBottom, ChartFrame, HeadroomRule, STATE_FILL, StateKeys } from "../../charts";
import { DataTable, Num, Swatch, figureText, formatValue, sourceAttrs, STATE_LABEL } from "../../ui";
import type { Piece } from "./model";

type Props = {
  title: string;
  reading: string;
  above: Piece[];
  below: Piece[];
};

const BAR = 66;
const GAP = 0;
const CHAR = 6.1;

const mag = (p: Piece) => Math.abs(p.figure.value ?? 0);

function SegmentRow({ pieces, y0, x, side }: { pieces: Piece[]; y0: number; x: (v: number) => number; side: "above" | "below" }) {
  let run = 0;
  return (
    <>
      {pieces.map((p) => {
        const from = run;
        run += mag(p);
        const xa = x(from);
        const w = Math.max(0, x(run) - xa);
        const value = formatValue(mag(p), "usd_m", { bare: true });
        const name = p.short ?? p.label;
        const nameFits = w >= name.length * CHAR + 14;
        const valueFits = w >= value.length * 7 + 12;
        const light = p.state === "free" || p.state === "owed";
        const textCls = `overview-op__text${light ? " is-light" : ""}${p.state === "pledged" ? " is-boxed" : ""}`;
        return (
          <g key={p.key} {...sourceAttrs(p.figure)} role="img" aria-label={`${p.label}: ${figureText(p.figure)}`}>
            <rect
              className={`overview-op__seg overview-op__seg--${p.state}`}
              x={xa}
              y={y0}
              width={w}
              height={BAR}
              fill={STATE_FILL[p.state === "none" ? "none" : p.state]}
            />
            {valueFits && (
              <text className={`${textCls} overview-op__value`} x={xa + 7} y={side === "above" ? y0 + 22 : y0 + BAR - 12}>
                {value}
              </text>
            )}
            {nameFits && (
              <text className={`${textCls} overview-op__name`} x={xa + 7} y={side === "above" ? y0 + 40 : y0 + BAR - 30}>
                {name}
              </text>
            )}
          </g>
        );
      })}
    </>
  );
}

export function OpeningPosition({ title, reading, above, below }: Props) {
  const total = (ps: Piece[]) => ps.reduce((a, p) => a + mag(p), 0);
  const top = Math.max(1, total(above), total(below));
  const rows = [
    ...above.map((p) => ({ key: p.key, item: p.label, state: `${STATE_LABEL[p.state]}, above the line`, figure: p.figure })),
    ...below.map((p) => ({ key: p.key, item: p.label, state: `${STATE_LABEL[p.state]}, below the line`, figure: p.figure })),
  ];

  return (
    <div className="overview-op">
      <ChartFrame
        title={title}
        reading={reading}
        level={3}
        height={BAR * 2 + GAP + 22 + 58}
        margin={{ top: 22, right: 12, bottom: 58, left: 2 }}
        minWidth={640}
        keys={<StateKeys states={["free", "pledged", "owed"]} />}
        table={
          <DataTable
            caption={title}
            hideCaption
            rowKey="key"
            columns={[
              { key: "item", header: "Item" },
              { key: "state", header: "State" },
              { key: "figure", header: "USD millions", align: "right", num: { bare: true } },
            ]}
            rows={rows}
          />
        }
      >
        {({ innerWidth }) => {
          const x = scaleLinear().domain([0, top]).range([0, innerWidth]).nice();
          const line = BAR;
          return (
            <>
              {x.ticks(8).map((t) => (
                <line key={t} className="mb-ax__grid" x1={x(t)} x2={x(t)} y1={0} y2={BAR * 2 + GAP} />
              ))}
              <text className="overview-op__side" x={0} y={-8}>
                Resources
              </text>
              <SegmentRow pieces={above} y0={line - BAR} x={x} side="above" />
              <SegmentRow pieces={below} y0={line + GAP} x={x} side="below" />
              <HeadroomRule y={line} x2={innerWidth} />
              <AxisBottom
                scale={x}
                ticks={x.ticks(8)}
                format={(v) => formatValue(v, "usd_m", { bare: true, digits: 0 })}
                label="USD millions, market value at the opening close"
                innerWidth={innerWidth}
                innerHeight={BAR * 2 + GAP}
              />
            </>
          );
        }}
      </ChartFrame>

      <div className="overview-op__ledger">
        <div>
          <h4 className="overview-op__ledger-h">Above the line</h4>
          <ul className="overview-ledger">
            {above.map((p) => (
              <li key={p.key}>
                <span className="overview-ledger__name">
                  <Swatch state={p.state} />
                  {p.label}
                </span>
                <Num figure={p.figure} />
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h4 className="overview-op__ledger-h">Below the line</h4>
          <ul className="overview-ledger">
            {below.map((p) => (
              <li key={p.key}>
                <span className="overview-ledger__name">
                  <Swatch state={p.state} />
                  {p.label}
                </span>
                <Num figure={p.figure} />
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
