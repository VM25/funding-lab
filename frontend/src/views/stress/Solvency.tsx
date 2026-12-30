/*
  A missed payment is a liquidity failure, not insolvency. Left: at the missed deadline, how
  many failing trials still had positive net asset value, and where the median net asset value
  stood against the opening value and against zero. Right: insolvency at any close.

  NavLine is a local chart: one number line of net asset value as a multiple of the opening
  value, zero (insolvency) drawn in ember, the opening value as a bone tick, and the median at
  failure with its 95% interval.
*/
import type { Figure } from "../../data/core";
import type { StressOutcomesData } from "../../data/stress-outcomes";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { useWidth } from "../../charts";
import { DatasetGate, Empty, Metric, Section, Unavailable, figureText, formatRatio, glossShare, sourceAttrs } from "../../ui";
import { cellKey, policyText, type StressIndex } from "./model";

function NavLine({ figure }: { figure: Figure }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const v = figure.status === "computed" ? figure.value : null;
  const hi = Math.max(1.25, (figure.upper ?? v ?? 1) * 1.08);
  const m = { l: 10, r: 14 };
  const w = Math.max(0, width - m.l - m.r);
  const x = (n: number) => m.l + (n / hi) * w;
  const H = 96;
  const y = 44;
  const narrow = width < 420;
  return (
    <div ref={ref} className="stress-navline">
      {width > 0 && v !== null && (
        <svg width={width} height={H} role="img" aria-label={`Median net asset value at the missed deadline: ${figureText(figure, { interval: true, digits: 3 })} of the opening value; insolvency is at zero.`}>
          <line className="stress-navline__axis" x1={x(0)} x2={x(hi)} y1={y} y2={y} />
          <line className="stress-navline__zero" x1={x(0)} x2={x(0)} y1={y - 14} y2={y + 14} />
          <text className="stress-navline__label is-ember" x={x(0)} y={y + 32}>
            {narrow ? "Zero" : "Zero: insolvent"}
          </text>
          <line className="stress-navline__open" x1={x(1)} x2={x(1)} y1={y - 10} y2={y + 10} />
          <text className="stress-navline__label" x={x(1)} y={y + 32} textAnchor="middle">
            Opening value
          </text>
          {figure.lower !== undefined && figure.upper !== undefined && (
            <rect className="stress-navline__band" x={x(figure.lower)} y={y - 6} width={Math.max(2, x(figure.upper) - x(figure.lower))} height={12} {...sourceAttrs(figure, "interval")} />
          )}
          <circle className="stress-navline__dot" cx={x(v)} cy={y} r={6} {...sourceAttrs(figure)} />
          <text className="stress-navline__value mb-figure" x={Math.min(x(v), width - 4)} y={y - 16} textAnchor={x(v) > width - 60 ? "end" : "middle"} {...sourceAttrs(figure)}>
            {formatRatio(v, 2, "x")}
          </text>
        </svg>
      )}
    </div>
  );
}

export function Solvency({ index }: { index: StressIndex }) {
  const state = useDataset<StressOutcomesData>("stress-outcomes");
  const { selection } = useSelection();
  const cell = index.cell(selection);
  const policy = policyText(selection.policy).toLowerCase();
  if (!cell) return null;

  return (
    <Section
      layout="split"
      id="stress-solvency"
      title="Missing a payment while still solvent"
      reading={index.data.notes.liquidityNotSolvency}
    >
      <DatasetGate state={state} shape="metric">
        {(data) => {
          const out = data.cells.find((c) => c.key === cellKey(selection));
          if (!cell || !out || out.status !== "computed") {
            return <Unavailable>{out?.reason ?? index.reason(selection)}</Unavailable>;
          }
          const at = out.solvencyAtFailure;
          return (
            <div className="stress-solv">
              <h3 className="stress-h3">At the missed deadline, {policy} policy</h3>
              {at ? (
                <>
                  <Metric
                    tone="plain"
                    label="Failing trials with positive net asset value"
                    figure={at.positiveNavShare}
                    gloss={glossShare(at.positiveNavShare, { noun: "failing trials" })}
                  />
                  <div className="stress-solv__line">
                    <p className="stress-solv__cap">Median net asset value at failure, as a multiple of the opening value</p>
                    <NavLine figure={at.navRatioMedian} />
                  </div>
                </>
              ) : (
                <Empty>No failure observed, so no net asset value at a missed deadline.</Empty>
              )}
            </div>
          );
        }}
      </DatasetGate>
      <DatasetGate state={state} shape="metric">
        {(data) => {
          const out = data.cells.find((c) => c.key === cellKey(selection));
          if (!cell || !out || out.status !== "computed" || !out.nav) return <span />;
          return (
            <div className="stress-solv">
              <h3 className="stress-h3">At any close in the horizon</h3>
              <Metric label="Insolvent: net asset value at or below zero" figure={out.nav.insolvency} noneText="No insolvency observed" />
            </div>
          );
        }}
      </DatasetGate>
    </Section>
  );
}
