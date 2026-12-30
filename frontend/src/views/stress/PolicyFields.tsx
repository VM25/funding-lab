/*
  The five policies under the same conditions, each as its own field of trials, and the
  policies compared on the same trials (paired differences) behind a disclosure.
*/
import type { StressDifferencesData } from "../../data/stress-differences";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { ChangeBars, ChartNum, TrialFieldGroup, type TrialFieldItem } from "../../charts";
import { DatasetGate, DataTable, Disclosure, Note, POLICIES, Section, Num } from "../../ui";
import { comboKey, MAIN_LAW, notComputedFigure, POLICY_KEY, POLICY_SLUG, type StressIndex } from "./model";

function Paired() {
  const state = useDataset<StressDifferencesData>("stress-differences");
  const { selection } = useSelection();
  const prefix = `${comboKey(selection)}|${MAIN_LAW}|`;
  const policy = POLICY_KEY[selection.policy];

  return (
    <DatasetGate state={state} shape="chart">
      {(data) => {
        const list = data.differences.filter((d) => d.key.startsWith(prefix) && (d.basePolicy.key === policy || d.otherPolicy.key === policy));
        if (!list.length) return <p className="stress-quiet">Not computed for these conditions.</p>;
        const sampled = list.some((r) => r.estimation.key !== "every_trial");
        const disclosure = list.find((r) => r.disclosure)?.disclosure;
        const rows = list.map((d) => ({ ...d, pair: `${d.otherPolicy.label} against ${d.basePolicy.label}` }));
        return (
          <div className="stress-paired">
            <ChangeBars
              title="Change in missed payments on the same trials"
              reading="Each bar is the first policy less the second, trial for trial; an open bar crosses zero and cannot be told apart from no change."
              rows={rows.map((d) => ({ key: d.key, label: d.pair, change: d.failure, policy: d.otherPolicy.key }))}
              worse="positive"
              axisTitle="Change in share of trials, percentage points"
              note={data.notes.differences}
            />
            <DataTable
              caption="Paired differences, first policy less second, on the same trials"
              rowKey="key"
              columns={[
                { key: "pair", header: "Comparison" },
                { key: "f", header: "Any missed payment", align: "right", render: (r) => <ChartNum figure={r.failure} interval /> },
                { key: "e", header: "At least USD 1 unpaid", align: "right", render: (r) => <ChartNum figure={r.economicFailure} interval /> },
                { key: "h", header: "Mean lowest headroom, USD millions", align: "right", render: (r) => <Num figure={r.headroomMean} interval bare /> },
              ]}
              rows={rows.map((r) => ({ ...r, f: "", e: "", h: "" }))}
              note={sampled ? "Comparisons with the optimising policy rest on a targeted sample of trials." : undefined}
            />
            {list.some((r) => r.precisionTargetMet === false) && <Note>Some of these intervals are less precise than targeted.</Note>}
            {disclosure && <Note lead="Optimising policy">{disclosure}</Note>}
          </div>
        );
      }}
    </DatasetGate>
  );
}

export function PolicyFields({ index }: { index: StressIndex }) {
  const { selection, setSelection } = useSelection();
  const combo = index.row(selection);
  if (!combo || combo.status !== "computed") return null;

  const items: TrialFieldItem[] = POLICIES.map((p) => {
    const s = { ...selection, policy: p.value };
    const c = index.cell(s);
    if (!c) return { key: p.value, label: p.label, policy: POLICY_KEY[p.value], figure: notComputedFigure(index, s) };
    return {
      key: p.value,
      label: p.label,
      policy: c.policy.key,
      figure: c.failure.contractual,
      negligible: c.failure.numerical.status === "computed" ? c.failure.numerical : undefined,
      population: c.failure.population,
    };
  });
  const hasOptimising = !!index.cell({ ...selection, policy: "optimising" });

  return (
    <Section
      layout="wide"
      id="stress-policies"
      title="Five policies, same conditions"
      className="stress-policies"
    >
      <TrialFieldGroup
        title="Missed payments or deliveries, by policy"
        reading="Each field counts the trials of one policy under the conditions above; choosing a field selects that policy."
        items={items}
        selectedKey={selection.policy}
        onSelect={(key) => {
          const slug = POLICIES.find((p) => p.value === key)?.value ?? POLICY_SLUG[key];
          if (slug) setSelection({ policy: slug });
        }}
      />
      {hasOptimising && <Note lead="Optimising policy">{index.data.notes.optimising}</Note>}
      <Disclosure summary="Policies compared trial for trial">
        <Paired />
      </Disclosure>
    </Section>
  );
}
