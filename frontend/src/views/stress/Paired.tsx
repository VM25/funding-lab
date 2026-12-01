import type { StressDifferencesData } from "../../data/stress-differences";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { DatasetGate, DataTable, Disclosure } from "../../ui";
import { comboKey, MAIN_LAW, POLICY_KEY } from "./model";
import { PpNum } from "./parts";

/** Policies compared on the same trials, for the selected combination and policy. */
export function Paired() {
  const state = useDataset<StressDifferencesData>("stress-differences");
  const { selection } = useSelection();
  const prefix = `${comboKey(selection)}|${MAIN_LAW}|`;
  const policy = POLICY_KEY[selection.policy];

  return (
    <Disclosure summary="Paired differences on the same trials">
      <DatasetGate state={state} shape="table">
        {(data) => {
          const rows = data.differences
            .filter((d) => d.key.startsWith(prefix) && (d.basePolicy.key === policy || d.otherPolicy.key === policy))
            .map((d) => ({ ...d, change: "", econ: "", head: d.headroomMean }));
          if (!rows.length) return <p className="mb-small">Not computed for this combination.</p>;
          const disclosure = rows.find((r) => r.disclosure)?.disclosure;
          const sampled = rows.some((r) => r.estimation.key !== "every_trial");
          return (
            <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-3)" }}>
              <DataTable
                caption="Change in outcome, second policy less first, on the same trials"
                rowKey="key"
                columns={[
                  { key: "pair", header: "Comparison", render: (r) => `${r.otherPolicy.label} against ${r.basePolicy.label}` },
                  { key: "change", header: "Failure incidence", align: "right", render: (r) => <PpNum figure={r.failure} interval /> },
                  { key: "econ", header: "Economically significant", align: "right", render: (r) => <PpNum figure={r.economicFailure} interval /> },
                  { key: "head", header: "Mean lowest headroom, USD millions", align: "right", num: { interval: true, bare: true } },
                ]}
                rows={rows}
                note={`${data.notes.differences}${sampled ? " Comparisons with the optimising policy rest on a targeted sample of trials." : ""}`}
              />
              {rows.some((r) => r.precisionTargetMet === false) && (
                <p className="mb-small">Some of these intervals are wider than targeted; read them as less precise.</p>
              )}
              {disclosure && <p className="mb-small">{disclosure}</p>}
            </div>
          );
        }}
      </DatasetGate>
    </Disclosure>
  );
}
