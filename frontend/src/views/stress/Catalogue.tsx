import { useMemo, useState } from "react";
import type { StressCatalogueData, CatalogueRow } from "../../data/stress-catalogue";
import type { Scenario, ScenarioOutcome, StressScenariosData } from "../../data/stress-scenarios";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { DatasetGate, DataTable, Empty, formatDay, Num, Segmented, sourceAttrs } from "../../ui";
import { FUND_KEY, fundLong } from "./model";
import { OutOf } from "./parts";

function OutcomeCell({ o }: { o: ScenarioOutcome }) {
  if (o.failed) {
    return (
      <span className="stress__oc stress__oc--fail">
        <span className="stress__oc-main" {...(o.failureDay ? sourceAttrs(o.failureDay) : {})}>
          Missed, {o.failureDay && o.failureDay.value !== null ? formatDay(o.failureDay.value) : ""}
        </span>
        <span className="stress__oc-sub">
          {[o.obligation?.label, o.party?.label].filter(Boolean).join(", ")}
          {o.numericalScale ? ". Negligible failure" : ""}
        </span>
      </span>
    );
  }
  return (
    <span className="stress__oc stress__oc--ok">
      <span className="stress__oc-main">
        <Num figure={o.minHeadroom} bare />
      </span>
      <span className="stress__oc-sub">lowest headroom</span>
    </span>
  );
}

export function Catalogue() {
  const scen = useDataset<StressScenariosData>("stress-scenarios");
  const cat = useDataset<StressCatalogueData>("stress-catalogue");
  const { selection } = useSelection();
  const [fundingPick, setFundingPick] = useState<string | undefined>(undefined);
  const [show, setShow] = useState<"failing" | "all">("failing");

  return (
    <section className="mb-stack stress__section" aria-labelledby="stress-cat-h">
      <h2 id="stress-cat-h" className="mb-h2">
        Which fixed market scenarios cause a missed payment?
      </h2>
      <DatasetGate state={scen} shape="table">
        {(sd) => {
          const fundKey = FUND_KEY[selection.fund];
          const countRows = sd.failingCounts
            .filter((c) => c.fund.key === fundKey)
            .map((c) => ({ ...c, label: `${c.funding.label}, ${c.standby.label}` }));
          return (
            <>
              <p className="stress__lede">
                {sd.notes.catalogue} {sd.notes.severity}
              </p>
              <DataTable
                caption="Failing scenarios by policy"
                rowKey="key"
                columns={[
                  { key: "label", header: "Funding and standby facility" },
                  ...sd.policies.map((p, i) => ({
                    key: p.key,
                    header: p.label,
                    align: "right" as const,
                    render: (r: (typeof countRows)[number]) => {
                      const f = r.byPolicy[i];
                      return f ? <OutOf figure={f} className={(f.events ?? f.value ?? 0) > 0 ? "stress__count--fail" : "stress__count--ok"} /> : null;
                    },
                  })),
                ]}
                rows={countRows}
                note={`${fundLong(selection.fund)}. Count of catalogue scenarios with a missed payment within the horizon, per policy.`}
              />
              <DatasetGate state={cat} shape="table">
                {(cd) => <ScenarioList sd={sd} cd={cd} fundingPick={fundingPick} setFundingPick={setFundingPick} show={show} setShow={setShow} />}
              </DatasetGate>
            </>
          );
        }}
      </DatasetGate>
    </section>
  );
}

type ListProps = {
  sd: StressScenariosData;
  cd: StressCatalogueData;
  fundingPick: string | undefined;
  setFundingPick: (v: string) => void;
  show: "failing" | "all";
  setShow: (v: "failing" | "all") => void;
};

function ScenarioList({ sd, cd, fundingPick, setFundingPick, show, setShow }: ListProps) {
  const { selection } = useSelection();
  const fundingOptions = useMemo(() => [...new Map(cd.rows.map((r) => [r.funding.key, r.funding])).values()], [cd]);
  const funding = fundingPick ?? (fundingOptions.some((f) => f.key === selection.funding) ? selection.funding : fundingOptions[0]?.key);
  const scenarios = useMemo(() => new Map(sd.scenarios.map((s) => [s.key, s])), [sd]);
  const rows = cd.rows
    .filter((r) => r.funding.key === funding)
    .map((r) => ({ ...r, scenarioInfo: scenarios.get(r.scenario.key) }))
    .filter((r) => show === "all" || r.outcomes.some((o) => o.failed))
    .sort((a, b) => (b.scenarioInfo?.severity.value ?? 0) - (a.scenarioInfo?.severity.value ?? 0));

  type R = CatalogueRow & { scenarioInfo: Scenario | undefined };

  return (
    <div className="mb-stack stress__catlist" style={{ ["--stack-gap" as string]: "var(--space-4)" }}>
      <h3 className="mb-h3">Scenario by scenario</h3>
      <p className="mb-small">
        {cd.fund.label}, {cd.standby.label}. Outcome under each policy, most severe scenario first.
      </p>
      {selection.fund !== "reference" && (
        <p className="mb-small">Scenario-by-scenario outcomes were published for this fund and standby facility only; other funds appear in the counts above.</p>
      )}
      <div className="stress__catcontrols">
        <Segmented
          legend="Funding"
          name="stress-cat-funding"
          value={funding ?? ""}
          options={fundingOptions.map((f) => ({ value: f.key, label: f.label.replace(/ funding$/, "") }))}
          onChange={setFundingPick}
        />
        <Segmented
          legend="Show"
          name="stress-cat-show"
          value={show}
          options={[
            { value: "failing", label: "Scenarios with a missed payment" },
            { value: "all", label: "All scenarios" },
          ]}
          onChange={(v) => setShow(v as "failing" | "all")}
        />
      </div>
      {rows.length === 0 ? (
        <Empty>No scenario causes a missed payment under any policy at this funding point.</Empty>
      ) : (
        <DataTable<R & Record<string, unknown>>
          caption="Outcome of each scenario by policy, most severe first"
          hideCaption
          rowKey="key"
          columns={[
            {
              key: "scenario",
              header: "Scenario",
              render: (r) => (
                <span className="stress__scen">
                  <span>{r.scenario.label}</span>
                  {r.scenarioInfo && <span className="stress__oc-sub">{r.scenarioInfo.description}</span>}
                </span>
              ),
            },
            { key: "severity", header: "Severity", align: "right", render: (r) => (r.scenarioInfo ? <Num figure={r.scenarioInfo.severity} /> : null) },
            { key: "equity", header: "Equity move", align: "right", render: (r) => (r.scenarioInfo ? <Num figure={r.scenarioInfo.equityMove} /> : null) },
            {
              key: "rate",
              header: "Five-year rate move",
              align: "right",
              render: (r) => (r.scenarioInfo ? <Num figure={r.scenarioInfo.fiveYearRateMove} /> : null),
            },
            ...cd.policies.map((p, i) => ({
              key: p.key,
              header: p.label,
              render: (r: R & Record<string, unknown>) => (r.outcomes[i] ? <OutcomeCell o={r.outcomes[i]} /> : null),
            })),
          ]}
          rows={rows as (R & Record<string, unknown>)[]}
          note="Lowest headroom in USD millions over the horizon where no payment is missed. Rate moves are changes in the five-year Treasury zero rate."
        />
      )}
    </div>
  );
}
