import { scaleLinear } from "d3-scale";
import type { LawComparison, StressDifferencesData } from "../../data/stress-differences";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { AxisBottom, ChartFrame, MarkerPath, POLICY_STYLE, PolicyMarker } from "../../charts";
import { DatasetGate, DataTable, exactDecimals, formatValue, sourceAttrs, type FundKey, type FundingKey, type MarketKey, type PolicyKey } from "../../ui";
import { comboKey, FUND_SLUG, FUNDING_SLUG, fundShort, fundingText, MARKET_SLUG, marketText, POLICY_SLUG } from "./model";
import { PpNum, ppText, toPoints } from "./parts";

type Row = {
  key: string;
  combo: string;
  comboLabel: string;
  policy: PolicyKey;
  policyLabel: string;
  item: LawComparison;
};

const ROW = 40;

/** A row whose change is still distinguishable from zero after adjustment for the number of comparisons. */
const holds = (c: LawComparison) =>
  c.failure.status === "computed" && c.adjustedP.status === "computed" && c.adjustedP.value !== null && c.adjustedP.value < 0.05;

/** The answer to the section question, built from the rows that hold after adjustment. */
function Verdict({ rows }: { rows: Row[] }) {
  const kept = rows.filter((r) => holds(r.item));
  const up = kept.filter((r) => (r.item.failure.value ?? 0) > 0);
  const down = kept.filter((r) => (r.item.failure.value ?? 0) < 0);
  const part = (r: Row) => (
    <>
      for {r.policyLabel} ({r.comboLabel}) by <PpNum figure={r.item.failure} />
    </>
  );
  const list = (rs: Row[]) =>
    rs.map((r, i) => (
      <span key={r.key}>
        {i > 0 ? " and " : ""}
        {part(r)}
      </span>
    ));
  if (!kept.length)
    return (
      <p className="stress__lede">
        <strong>No.</strong> After adjustment for the number of comparisons, no row shows a distinguishable change.
      </p>
    );
  const word = up.length && down.length ? "Mixed." : "In part.";
  return (
    <p className="stress__lede">
      <strong>{word}</strong>
      {up.length > 0 && <> Normal-distribution moves raise failure incidence {list(up)}.</>}
      {down.length > 0 && <> Normal-distribution moves lower failure incidence {list(down)}.</>} After adjustment for the number of
      comparisons, no other row differs{up.length && down.length ? ", so no single direction is stated" : ""}. Rows that hold after
      adjustment carry a filled square.
    </p>
  );
}

function toRows(list: LawComparison[]): Row[] {
  return list
    .filter((c) => c.baseLaw.key !== c.otherLaw.key && c.basePolicy.key === c.otherPolicy.key)
    .map((c) => {
      const fund = FUND_SLUG[c.fund.key] as FundKey;
      const funding = FUNDING_SLUG[c.funding.key] as FundingKey;
      const market = MARKET_SLUG[c.market.key] as MarketKey;
      return {
        key: c.key,
        combo: comboKey({ fund, funding, market }),
        comboLabel: `${fundShort(fund)}, ${fundingText(funding)}, ${marketText(market)}`,
        policy: POLICY_SLUG[c.basePolicy.key] as PolicyKey,
        policyLabel: c.basePolicy.label,
        item: c,
      };
    });
}

export function LawSensitivity() {
  const state = useDataset<StressDifferencesData>("stress-differences");
  const { selection } = useSelection();
  const current = comboKey(selection);

  return (
    <section className="mb-stack stress__section" aria-labelledby="stress-law-h">
      <h2 id="stress-law-h" className="mb-h2">
        Do fatter market tails change the result?
      </h2>
      <DatasetGate state={state} shape="chart">
        {(data) => {
          const rows = toRows(data.lawSensitivity);
          if (!rows.length) return <p className="mb-small">Not computed.</p>;
          const vals = rows.flatMap((r) => [r.item.failure.lower ?? 0, r.item.failure.upper ?? 0, r.item.failure.value ?? 0].map(toPoints));
          const lo = Math.min(0, ...vals);
          const hi = Math.max(0, ...vals);
          const span = hi - lo || 1;
          const groups = [...new Set(rows.map((r) => r.combo))];
          const inSelection = rows.some((r) => r.combo === current);
          return (
            <>
              <Verdict rows={rows} />
              <p className="stress__lede">
                {data.notes.law} Normal-distribution moves were modelled for these combinations and policies only.
                {inSelection ? " Rows for the current selection are set in bold." : ""}
              </p>
              <ChartFrame
                title="Change in failure incidence, normal-distribution against fat-tailed moves"
                reading="Each row is one policy in one combination: the change in the share of trials with a missed payment when daily moves follow a normal distribution, with the 95% interval; an interval crossing zero shows no distinguishable change."
                height={rows.length * ROW + groups.length * 22 + 70}
                margin={{ top: 12, right: 110, bottom: 56, left: 220 }}
                minWidth={640}
                keys={
                  <span className="mb-keys">
                    <span className="mb-key">
                      <svg width={12} height={12} aria-hidden="true" focusable="false">
                        <rect className="stress__law-holds" x={2} y={2} width={8} height={8} />
                      </svg>
                      Distinguishable from zero after adjustment for the number of comparisons
                    </span>
                  </span>
                }
                table={
                  <DataTable
                    caption="Failure incidence with fat-tailed and normal-distribution daily moves"
                    hideCaption
                    rowKey="key"
                    columns={[
                      { key: "label", header: "Combination and policy" },
                      { key: "base", header: "Fat-tailed", align: "right", num: { count: true } },
                      { key: "other", header: "Normal distribution", align: "right", num: { count: true } },
                      { key: "change", header: "Change", align: "right", render: (r) => <PpNum figure={r.item.failure} interval /> },
                      {
                        key: "adjusted",
                        header: "After adjustment for the number of comparisons",
                        render: (r) => (
                          <span {...sourceAttrs(r.item.adjustedP)}>{holds(r.item) ? "Distinguishable from zero" : "Not distinguishable"}</span>
                        ),
                      },
                    ]}
                    rows={rows.map((r) => ({ ...r, label: `${r.comboLabel}: ${r.policyLabel}`, base: r.item.base, other: r.item.other, change: "", adjusted: "" }))}
                    note={data.notes.differences}
                  />
                }
              >
                {({ innerWidth, innerHeight }) => {
                  const x = scaleLinear().domain([lo - span * 0.05, hi + span * 0.05]).range([0, innerWidth]).nice();
                  let yCursor = 0;
                  const placed: { r: Row; cy: number; head?: number }[] = [];
                  for (const g of groups) {
                    const head = yCursor + 14;
                    yCursor += 22;
                    rows
                      .filter((r) => r.combo === g)
                      .forEach((r, i) => {
                        placed.push({ r, cy: yCursor + ROW / 2, head: i === 0 ? head : undefined });
                        yCursor += ROW;
                      });
                  }
                  return (
                    <>
                      {x.ticks(6).map((t) => (
                        <line key={t} className="mb-ax__grid" x1={x(t)} x2={x(t)} y1={0} y2={innerHeight} />
                      ))}
                      <line className="stress__zero" x1={x(0)} x2={x(0)} y1={0} y2={innerHeight} />
                      {placed.map(({ r, cy, head }) => {
                        const f = r.item.failure;
                        const color = POLICY_STYLE[r.policy].color;
                        const sel = r.combo === current;
                        return (
                          <g key={r.key} className={`stress__law${sel ? " is-selected" : ""}`} {...sourceAttrs(f)} role="img" aria-label={`${r.comboLabel}, ${r.policyLabel}: ${ppText(f, true)}`}>
                            {head !== undefined && (
                              <text className="stress__law-group" x={-216} y={head}>
                                {r.comboLabel}
                              </text>
                            )}
                            <text className="stress__law-label" x={-14} y={cy} dy="0.32em" textAnchor="end">
                              {r.policyLabel}
                            </text>
                            {f.value !== null && f.lower !== undefined && f.upper !== undefined && (
                              <>
                                <line x1={x(toPoints(f.lower))} x2={x(toPoints(f.upper))} y1={cy} y2={cy} stroke={color} strokeWidth={2.5} />
                                <line x1={x(toPoints(f.lower))} x2={x(toPoints(f.lower))} y1={cy - 6} y2={cy + 6} stroke={color} strokeWidth={2} />
                                <line x1={x(toPoints(f.upper))} x2={x(toPoints(f.upper))} y1={cy - 6} y2={cy + 6} stroke={color} strokeWidth={2} />
                              </>
                            )}
                            {f.value !== null ? (
                              <PolicyMarker policy={r.policy} x={x(toPoints(f.value))} y={cy} size={11} />
                            ) : (
                              <MarkerPath shape="ring" x={x(0)} y={cy} size={11} color={color} />
                            )}
                            {holds(r.item) && <rect className="stress__law-holds" x={innerWidth + 4} y={cy - 4} width={8} height={8} />}
                            <text className="stress__law-val" x={innerWidth + 18} y={cy} dy="0.32em" {...sourceAttrs(f)}>
                              {ppText(f)}
                            </text>
                          </g>
                        );
                      })}
                      <AxisBottom
                        scale={x}
                        ticks={x.ticks(6)}
                        format={(v) => formatValue(v, "pp", { bare: true, digits: exactDecimals(v, 2) })}
                        label="Change in failure incidence, percentage points"
                        innerWidth={innerWidth}
                        innerHeight={innerHeight}
                      />
                    </>
                  );
                }}
              </ChartFrame>
              {!inSelection && (
                <p className="mb-small">
                  The current selection, {fundShort(selection.fund)} with {fundingText(selection.funding)} funding and {marketText(selection.market)} market, was
                  modelled with fat-tailed moves only.
                </p>
              )}
            </>
          );
        }}
      </DatasetGate>
    </section>
  );
}
