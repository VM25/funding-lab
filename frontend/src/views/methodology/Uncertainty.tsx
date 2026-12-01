/*
  Uncertainty, shown with published results: one failure rate with its interval, one result
  with no failure observed and its bound, and the five policies of one combination drawn with
  their intervals. Figures come from the institution dataset.
*/
import { IntervalDotPlot } from "../../charts";
import type { Figure } from "../../data/core";
import { useDataset } from "../../data/core";
import type { ConfigurationProfile, InstitutionData, PolicyResult, ResilienceRow } from "../../data/institution";
import type { ReactNode } from "react";
import { DatasetGate, Empty, Num, figureText, policyLabel, type PolicyKey } from "../../ui";

/** Dataset policy keys to the shared policy slugs. Keys never reach the page. */
const POLICY_SLUG: Record<string, PolicyKey> = {
  no_sales: "never-sells",
  waterfall: "waterfall",
  buffer: "buffer",
  borrowed_buffer: "borrowed-buffer",
  rolling_horizon: "optimising",
};

function row(config: ConfigurationProfile, funding: string, market: string): ResilienceRow | undefined {
  return config.resilience.find((r) => r.computed && r.funding.key === funding && r.market.key === market);
}

function policy(r: ResilienceRow | undefined, key: string): PolicyResult | undefined {
  return r?.policies.find((p) => p.policy.key === key);
}

function lowerFirst(text: string): string {
  return text.charAt(0).toLowerCase() + text.slice(1);
}

function Example({
  term,
  figure,
  context,
  level,
  children,
}: {
  term: string;
  figure: Figure;
  context: string;
  level: Figure | undefined;
  children: (level: ReactNode) => ReactNode;
}) {
  return (
    <div className="methodology__example">
      <dt className="methodology__example-term">{term}</dt>
      <dd className="methodology__example-body">
        <Num figure={figure} size="large" count interval intervalLabel={level ? `${figureText(level)} interval` : "Interval"} />
        <p className="methodology__example-context">{context}</p>
        <p>{children(level ? <Num figure={level} /> : "stated")}</p>
      </dd>
    </div>
  );
}

export function Uncertainty({ level }: { level: Figure | undefined }) {
  const state = useDataset<InstitutionData>("institution");
  return (
    <DatasetGate state={state} shape="chart">
      {(data) => {
        const config = data.configurations[0];
        const stressed = config && row(config, "tightened", "rate_stressed");
        const full = config && row(config, "tightened", "full");
        const withInterval = policy(stressed, "waterfall");
        const noFailure = policy(full, "buffer");
        if (!config || !stressed || !full || !withInterval || !noFailure) {
          return <Empty>The published example rates could not be found.</Empty>;
        }
        const label = (r: ResilienceRow, p: PolicyResult) =>
          `${config.label}, ${lowerFirst(r.funding.label)}, ${lowerFirst(r.market.label)}, ${lowerFirst(p.policy.label)} policy.`;
        return (
          <div className="methodology__uncertainty">
            <dl className="methodology__examples">
              <Example term="A rate with an interval" figure={withInterval.incidence} context={label(stressed, withInterval)} level={level}>
                {(lv) => (
                  <>
                    The share of trials with a missed payment, with the range of rates consistent with that count at the {lv} level.
                  </>
                )}
              </Example>
              <Example term="No failure observed" figure={noFailure.incidence} context={label(full, noFailure)} level={level}>
                {(lv) => (
                  <>
                    No trial missed a payment. The upper bound is the largest rate consistent with zero failures at the {lv} level.
                    Failure remains possible: the short forwards' margin calls have no upper limit as equities rise.
                  </>
                )}
              </Example>
            </dl>
            <IntervalDotPlot
              title="Failure incidence by policy"
              reading={`${config.label}, ${lowerFirst(full.funding.label)}, ${lowerFirst(full.market.label)}. A solid line spans the interval around each rate; a dashed line runs from zero to the upper bound where no failure was observed; an outlined empty row was not computed.`}
              xLabel="Trials with a missed payment, % of trials"
              rows={full.policies.map((p) => {
                const slug = POLICY_SLUG[p.policy.key];
                return { key: p.policy.key, label: slug ? policyLabel(slug) : p.policy.label, policy: slug, figure: p.incidence };
              })}
            />
          </div>
        );
      }}
    </DatasetGate>
  );
}
