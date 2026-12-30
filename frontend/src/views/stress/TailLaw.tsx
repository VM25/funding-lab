/*
  Fat-tailed against normal-distribution daily market moves, on the same trials, for the four
  combinations and three policies where both were modelled. The verdict is stated in both
  directions from the rows that remain distinguishable from zero after adjustment for the number
  of comparisons; every other row is shown as measured.
*/
import type { LawComparison, StressDifferencesData } from "../../data/stress-differences";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { ChangeBars, ChartNum } from "../../charts";
import { DatasetGate, Section, DataTable, Disclosure, sourceAttrs, type FundKey, type FundingKey, type MarketKey } from "../../ui";
import { comboKey, POLICY_KEY, FUND_SLUG, FUNDING_SLUG, fundShort, fundingText, MARKET_SLUG, marketText, type StressIndex } from "./model";

type Row = { key: string; combo: string; comboLabel: string; policyLabel: string; policy: string; item: LawComparison };

/** Distinguishable from zero after adjustment for the number of comparisons. */
const holds = (c: LawComparison) =>
  c.failure.status === "computed" && c.adjustedP.status === "computed" && c.adjustedP.value !== null && c.adjustedP.value < 0.05;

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
        comboLabel: `${fundShort(fund)}, ${fundingText(funding).toLowerCase()} lending, ${marketText(market).toLowerCase()}`,
        policyLabel: c.basePolicy.label,
        policy: c.basePolicy.key,
        item: c,
      };
    });
}

function Verdict({ rows }: { rows: Row[] }) {
  const kept = rows.filter((r) => holds(r.item));
  const up = kept.filter((r) => (r.item.failure.value ?? 0) > 0);
  const down = kept.filter((r) => (r.item.failure.value ?? 0) < 0);
  const list = (rs: Row[]) =>
    rs.map((r, i) => (
      <span key={r.key}>
        {i > 0 ? " and " : ""}
        {r.policyLabel.toLowerCase()} ({r.comboLabel}) by <ChartNum figure={r.item.failure} />
      </span>
    ));
  if (!kept.length) {
    return (
      <p className="stress-verdict">
        <strong>No.</strong> After adjustment for the number of comparisons, no row shows a distinguishable change.
      </p>
    );
  }
  return (
    <div className="stress-verdict">
      <p className="stress-verdict__word">{up.length && down.length ? "Both directions." : "In part."}</p>
      {up.length > 0 && <p>Normal-distribution moves raise failures for {list(up)}.</p>}
      {down.length > 0 && <p>Normal-distribution moves lower failures for {list(down)}.</p>}
      <p className="stress-quiet">
        No other row differs after adjustment for the number of comparisons{up.length && down.length ? ", so no single direction holds" : ""}.
      </p>
    </div>
  );
}

export function TailLaw({ index }: { index: StressIndex }) {
  const state = useDataset<StressDifferencesData>("stress-differences");
  const { selection } = useSelection();
  const current = comboKey(selection);
  const modelled = index.row(selection)?.status === "computed";

  return (
    <Section id="stress-tails" title="Does a fatter-tailed market change the answer?" className="stress-tails">
      <DatasetGate state={state} shape="chart">
        {(data) => {
          const rows = toRows(data.lawSensitivity);
          if (!rows.length) return <p className="stress-quiet">Not computed.</p>;
          const inSelection = rows.some((r) => r.combo === current);
          const selectedRow = rows.find((r) => r.combo === current && r.policy === POLICY_KEY[selection.policy]);
          return (
            <>
              <Verdict rows={rows} />
              <ChangeBars
                title="Change in missed payments with normal-distribution moves"
                reading={`${data.notes.law} An open bar crosses zero; a filled ember bar means more failures with normal moves.`}
                rows={rows.map((r) => ({
                  key: r.key,
                  label: r.policyLabel,
                  sublabel: holds(r.item) ? `${r.comboLabel}, holds after adjustment` : r.comboLabel,
                  change: r.item.failure,
                  policy: r.policy,
                }))}
                worse="positive"
                axisTitle="Normal less fat-tailed, percentage points"
                selectedKey={selectedRow?.key}
                note={
                  inSelection || !modelled
                    ? "Normal-distribution moves were modelled for these combinations and policies only."
                    : "Normal-distribution moves were modelled for these combinations and policies only; the current conditions were modelled with fat-tailed moves alone."
                }
              />
              <Disclosure summary="Both sets of trials, side by side">
                <DataTable
                  caption="Share of trials with a missed payment under fat-tailed and normal-distribution daily moves"
                  rowKey="key"
                  columns={[
                    { key: "label", header: "Policy and conditions" },
                    { key: "base", header: "Fat-tailed", align: "right", num: { count: true } },
                    { key: "other", header: "Normal distribution", align: "right", num: { count: true } },
                    { key: "change", header: "Change", align: "right", render: (r) => <ChartNum figure={r.item.failure} interval /> },
                    {
                      key: "adj",
                      header: "After adjustment for the number of comparisons",
                      render: (r) => <span {...sourceAttrs(r.item.adjustedP)}>{holds(r.item) ? "Distinguishable from zero" : "Not distinguishable"}</span>,
                    },
                  ]}
                  rows={rows.map((r) => ({ ...r, label: `${r.policyLabel}, ${r.comboLabel}`, base: r.item.base, other: r.item.other, change: "", adj: "" }))}
                  current={selectedRow?.key}
                  note={data.notes.differences}
                />
              </Disclosure>
            </>
          );
        }}
      </DatasetGate>
    </Section>
  );
}
