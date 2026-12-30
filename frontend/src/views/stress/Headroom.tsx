/*
  How close to the payment line the trials come: the lowest headroom over the horizon for every
  policy (median, mean and the 1-in-20 and 1-in-100 lower tail, with intervals) against the zero
  line below which a payment is missed, then what is missed when a payment fails.
*/
import type { StressOutcomesData } from "../../data/stress-outcomes";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { Distribution, type DistRow } from "../../charts";
import { DatasetGate, Metric, POLICIES, Section, Unavailable, formatCount, glossShare } from "../../ui";
import { cellKey, policyText, type StressIndex } from "./model";

function Shortfall({ index }: { index: StressIndex }) {
  const state = useDataset<StressOutcomesData>("stress-outcomes");
  const { selection } = useSelection();
  const policy = policyText(selection.policy).toLowerCase();
  return (
    <DatasetGate state={state} shape="metric">
      {(data) => {
        const out = data.cells.find((c) => c.key === cellKey(selection));
        if (!out || out.status !== "computed" || !out.shortfall) {
          return <p className="stress-quiet">What is missed: Not computed. {out?.reason ?? index.reason(selection) ?? ""}</p>;
        }
        const s = out.shortfall;
        const cause = s.leadingCause;
        return (
          <div className="stress-shortfall">
            <h3 className="stress-h3">When a payment is missed, {policy} policy</h3>
            <div className="stress-shortfall__grid">
              <Metric
                label="Mean unmet amount at failure"
                figure={s.meanShare}
                gloss="of opening net asset value of USD 100m"
              />
              <Metric
                label="Median unmet amount at failure"
                figure={s.medianShare}
                gloss="of opening net asset value of USD 100m"
              />
              {cause ? (
                <Metric
                  tone="plain"
                  label={`Most often missed: ${cause.obligation.label.toLowerCase()} to ${cause.party.label}`}
                  figure={cause.share}
                  gloss={glossShare(cause.share, { noun: "failing trials" })}
                />
              ) : (
                <p className="stress-quiet">No failure observed, so no missed obligation.</p>
              )}
            </div>
            <p className="stress-quiet">{data.notes.shortfall} A fuller distribution of unmet amounts: Not computed.</p>
          </div>
        );
      }}
    </DatasetGate>
  );
}

export function Headroom({ index }: { index: StressIndex }) {
  const { selection, setSelection } = useSelection();
  const combo = index.row(selection);
  if (!combo || combo.status !== "computed") return null;
  const rows: DistRow[] = POLICIES.flatMap((p) => {
    const c = index.cell({ ...selection, policy: p.value });
    if (!c) return [];
    const h = c.headroom;
    return [
      {
        key: p.value,
        label: p.label,
        policy: c.policy.key,
        marks: [
          { key: "q01", label: "1 in 100 lower", figure: h.q01 },
          { key: "q05", label: "1 in 20 lower", figure: h.q05 },
          { key: "median", label: "Median", figure: h.median },
          { key: "mean", label: "Mean", figure: h.mean },
        ],
      },
    ];
  });

  return (
    <Section
      layout="wide"
      id="stress-headroom"
      title="How close the trials come to the line"
      reading={index.data.notes.headroom}
    >
      {rows.length ? (
        <Distribution
          title={`Lowest headroom over ${formatCount(index.data.horizonDays.value ?? 30)} business days, by policy`}
          reading="Each strip runs from the 1-in-100 low to the median and mean; anything left of zero is a missed payment."
          rows={rows}
          threshold={{ value: 0, label: "Below zero: a payment missed" }}
          axisTitle="Lowest headroom, USD millions"
          selectedKey={selection.policy}
          onSelect={(key) => setSelection({ policy: key as (typeof POLICIES)[number]["value"] })}
        />
      ) : (
        <Unavailable height={280}>{index.reason(selection)}</Unavailable>
      )}
      {index.cell(selection) ? <Shortfall index={index} /> : null}
    </Section>
  );
}
