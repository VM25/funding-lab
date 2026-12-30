/*
  The catalogue of deterministic market scenarios. First, for the selected fund, how many of the
  scenarios end in a missed payment under each policy, drawn as one small square per scenario
  (ember where a payment is missed). Then, for the reference fund, every scenario with its move
  and the outcome under each policy, most severe first.
*/
import { useMemo, useState } from "react";
import type { CatalogueRow, StressCatalogueData } from "../../data/stress-catalogue";
import type { Figure } from "../../data/core";
import type { Scenario, ScenarioOutcome, StressScenariosData } from "../../data/stress-scenarios";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { PolicySwatch } from "../../charts";
import { DatasetGate, DataTable, Empty, Note, Num, Section, Switch, formatDay, formatOutOf, sourceAttrs, NEGLIGIBLE_TEXT } from "../../ui";
import { FUND_KEY, fundLong } from "./model";

function Blocks({ figure }: { figure: Figure }) {
  const total = figure.trials ?? 0;
  const events = figure.events ?? figure.value ?? 0;
  return (
    <span className="stress-blocks">
      <span className="stress-blocks__field" aria-hidden="true">
        {Array.from({ length: total }, (_, i) => (
          <span key={i} className={i < events ? "is-fail" : undefined} />
        ))}
      </span>
      <span className={`stress-blocks__count mb-figure${events > 0 ? " is-ember" : ""}`} {...sourceAttrs(figure, "count")}>
        {formatOutOf(events, total)}
      </span>
    </span>
  );
}

function Counts({ sd }: { sd: StressScenariosData }) {
  const { selection } = useSelection();
  const fundKey = FUND_KEY[selection.fund];
  const fOrder = sd.funding.map((f) => f.key);
  const sOrder = sd.standby.map((s) => s.key);
  const rows = sd.failingCounts
    .filter((c) => c.fund.key === fundKey)
    .sort((a, b) => fOrder.indexOf(a.funding.key) - fOrder.indexOf(b.funding.key) || sOrder.indexOf(a.standby.key) - sOrder.indexOf(b.standby.key));
  if (!rows.length) return <p className="stress-quiet">Not computed for this fund.</p>;
  return (
    <div className="stress-counts-wrap">
      <p id="stress-counts-cap" className="stress-counts__cap">
        Scenarios ending in a missed payment, {fundLong(selection.fund).replace(/^Reference fund/, "reference fund")}
      </p>
      <div className="stress-counts" role="region" aria-labelledby="stress-counts-cap" tabIndex={0}>
      <table>
        <caption className="mb-visually-hidden">Scenarios ending in a missed payment by lender behaviour, standby facility and policy</caption>
        <thead>
          <tr>
            <th scope="col">Lender behaviour and standby facility</th>
            {sd.policies.map((p) => (
              <th key={p.key} scope="col">
                <span className="stress-counts__policy">
                  <PolicySwatch policy={p.key} />
                  {p.label}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key}>
              <th scope="row">
                <span className="stress-counts__fund">{r.funding.label}</span>
                <span className="stress-counts__standby">{r.standby.label.replace(/USD /g, "USD\u00a0")}</span>
              </th>
              {r.byPolicy.map((f, i) => (
                <td key={sd.policies[i]?.key ?? i}>
                  <Blocks figure={f} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      </div>
    </div>
  );
}

function Outcome({ o }: { o: ScenarioOutcome }) {
  if (o.failed) {
    return (
      <span className="stress-oc stress-oc--fail">
        <span className="stress-oc__main" {...(o.failureDay ? sourceAttrs(o.failureDay) : {})}>
          Missed, {o.failureDay && o.failureDay.value !== null ? formatDay(o.failureDay.value) : ""}
        </span>
        <span className="stress-oc__sub">
          {[o.obligation?.label, o.party?.label].filter(Boolean).join(", ")}
          {o.numericalScale ? `. ${NEGLIGIBLE_TEXT}` : ""}
        </span>
      </span>
    );
  }
  return (
    <span className="stress-oc">
      <span className="stress-oc__main">
        <Num figure={o.minHeadroom} bare />
      </span>
      <span className="stress-oc__sub">lowest headroom</span>
    </span>
  );
}

function Scenarios({ sd, cd }: { sd: StressScenariosData; cd: StressCatalogueData }) {
  const { selection } = useSelection();
  const fundingOptions = useMemo(() => [...new Map(cd.rows.map((r) => [r.funding.key, r.funding])).values()], [cd]);
  const [pick, setPick] = useState<string | undefined>(undefined);
  const [show, setShow] = useState<"failing" | "all">("failing");
  const funding = pick ?? (fundingOptions.some((f) => f.key === selection.funding) ? selection.funding : fundingOptions[0]?.key);
  const info = useMemo(() => new Map(sd.scenarios.map((s) => [s.key, s])), [sd]);

  type R = CatalogueRow & { scenarioInfo: Scenario | undefined } & Record<string, unknown>;
  const rows = cd.rows
    .filter((r) => r.funding.key === funding)
    .map((r) => ({ ...r, scenarioInfo: info.get(r.scenario.key) }) as R)
    .filter((r) => show === "all" || r.outcomes.some((o) => o.failed))
    .sort((a, b) => (b.scenarioInfo?.severity.value ?? 0) - (a.scenarioInfo?.severity.value ?? 0));

  return (
    <div className="stress-scen">
      <h3 className="stress-h3">Scenario by scenario</h3>
      <p className="stress-quiet">
        {cd.fund.label}. {cd.standby.label}. {sd.notes.severity}
        {selection.fund !== "reference" ? " Scenario-by-scenario outcomes were published for the reference fund only; other funds appear in the counts above." : ""}
      </p>
      <div className="stress-scen__controls">
        <Switch
          legend="Lender behaviour"
          name="stress-scen-funding"
          value={funding ?? ""}
          options={fundingOptions.map((f) => ({ value: f.key, label: f.label.replace(/ funding$/, "") }))}
          onChange={setPick}
        />
        <Switch
          legend="Show"
          name="stress-scen-show"
          value={show}
          options={[
            { value: "failing", label: "With a missed payment" },
            { value: "all", label: "Every scenario" },
          ]}
          onChange={(v) => setShow(v as "failing" | "all")}
        />
      </div>
      {rows.length === 0 ? (
        <Empty>No scenario ends in a missed payment under any policy for this lender behaviour. Show every scenario to see the lowest headroom of each.</Empty>
      ) : (
        <div className="stress-scen__list">
          <DataTable<R>
            caption="Outcome of each scenario by policy, most severe first"
            hideCaption
            rowKey="key"
            columns={[
              {
                key: "scenario",
                header: "Scenario",
                render: (r) => (
                  <span className="stress-scen__name">
                    <span>{r.scenario.label}</span>
                    {r.scenarioInfo && <span className="stress-oc__sub">{r.scenarioInfo.description}</span>}
                  </span>
                ),
              },
              { key: "sev", header: "Severity", align: "right", render: (r) => (r.scenarioInfo ? <Num figure={r.scenarioInfo.severity} /> : null) },
              { key: "eq", header: "Equity move", align: "right", render: (r) => (r.scenarioInfo ? <Num figure={r.scenarioInfo.equityMove} /> : null) },
              { key: "rt", header: "Five-year rate move", align: "right", render: (r) => (r.scenarioInfo ? <Num figure={r.scenarioInfo.fiveYearRateMove} /> : null) },
              ...cd.policies.map((p, i) => ({
                key: `p${i}`,
                header: p.label,
                render: (r: R) => (r.outcomes[i] ? <Outcome o={r.outcomes[i]} /> : null),
              })),
            ]}
            rows={rows}
            note="Lowest headroom in USD millions over the horizon where no payment is missed. Rate moves are changes in the five-year Treasury zero rate."
          />
        </div>
      )}
    </div>
  );
}

export function Catalogue() {
  const scen = useDataset<StressScenariosData>("stress-scenarios");
  const cat = useDataset<StressCatalogueData>("stress-catalogue");
  return (
    <Section id="stress-catalogue" title="Fixed market scenarios, outcome by policy" className="stress-catalogue">
      <DatasetGate state={scen} shape="table">
        {(sd) => (
          <>
            <p className="stress-lead">{sd.notes.catalogue}</p>
            <Counts sd={sd} />
            <Note>One square per scenario in the catalogue; ember squares end in a missed payment.</Note>
            <DatasetGate state={cat} shape="table">
              {(cd) => <Scenarios sd={sd} cd={cd} />}
            </DatasetGate>
          </>
        )}
      </DatasetGate>
    </Section>
  );
}
