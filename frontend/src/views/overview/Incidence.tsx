/*
  How often cash runs out: the selected fund in the selected market, one field of marks per
  policy, one mark per modelled 30-day outcome, failures in ember. Three rows, one per lender
  behaviour, so the ember spreading down the page is the tightening itself.
  Feeds: institution.configurations[].resilience[].policies[].incidence (and .solvency for the
  table behind the disclosure), institution.conditioning, numerical_scale, optimising_disclosure;
  stress.cells[].failure (contractual, population) for the optimising policy's sampled trials.
*/
import { SelectionBar, type Selection } from "../../app/selection";
import { TrialFieldGroup, type TrialFieldItem } from "../../charts";
import type { Figure } from "../../data/core";
import type { ConfigurationProfile, InstitutionData, ResilienceRow } from "../../data/institution";
import type { StressCell, StressData } from "../../data/stress";
import {
  DataTable,
  Disclosure,
  Loading,
  LoadError,
  Note,
  Section,
  Unavailable,
  fundLabel,
  marketLabel,
  policyLabel,
  type FundingKey,
  type PolicyKey,
} from "../../ui";
import { FUNDING_ORDER, POLICY_KEY, POLICY_SLUG, listText, lowerFirst, marketAvailable, reasonText, rowsFor } from "./model";

const FUNDING_WORDS: Record<FundingKey, string> = {
  normal: "Normal lending",
  tightened: "Tightened lending",
  severe: "Severe lending",
};

type Loaded<T> = { data: T | undefined; error: string | undefined; loading: boolean };

const isOptimising = (key: string) => key === POLICY_KEY.optimising;

/** The optimising policy has a published estimate in this row (drawn from a targeted sample). */
const hasSampled = (row: ResilienceRow) => row.policies.some((p) => isOptimising(p.policy.key) && p.incidence.status !== "not_computed");

/**
 * The stress results of the optimising policy for one fund, lender behaviour and market. The
 * same estimate is published there with the count of sampled trials behind the estimate and
 * the count of trials the sample stands for; the institution figure omits the sampled count.
 */
function sampledCell(stress: StressData | undefined, config: ConfigurationProfile, row: ResilienceRow, law: string): StressCell | undefined {
  return stress?.cells.find(
    (c) =>
      c.fund.key === config.key &&
      c.funding.key === row.funding.key &&
      c.market.key === row.market.key &&
      c.law.key === law &&
      isOptimising(c.policy.key),
  );
}

function itemsOf(row: ResilienceRow, sampled: StressCell | undefined): TrialFieldItem[] {
  const full = row.policies.find((p) => p.incidence.status !== "not_computed" && !isOptimising(p.policy.key))?.incidence;
  return row.policies.map((p) => {
    const slug = POLICY_SLUG[p.policy.key];
    const item = { key: p.policy.key, label: slug ? policyLabel(slug) : p.policy.label, policy: p.policy.key };
    // The field prints "Not computed" itself, so the reason is passed without that lead.
    if (p.incidence.status === "not_computed") return { ...item, figure: { ...p.incidence, note: reasonText(p.incidence) } };
    if (!isOptimising(p.policy.key)) return { ...item, figure: p.incidence };
    // The optimising policy is estimated on a weighted sample. The stress results carry the same
    // estimate with the sampled-trial count and the trials the sample stands for; those are used
    // when both publications agree on the estimate.
    const published = sampled?.failure.contractual;
    const agrees = !!published && published.status === p.incidence.status && published.value === p.incidence.value && published.events === p.incidence.events;
    const population: Figure | undefined =
      (agrees ? sampled?.failure.population : undefined) ??
      (full?.trials ? { value: full.trials, unit: "count", status: "computed", source: full.source } : undefined);
    return { ...item, figure: agrees && published ? published : p.incidence, population };
  });
}

function readingFor(row: ResilienceRow): string {
  const label = (key: string) => {
    const slug = POLICY_SLUG[key];
    return lowerFirst(slug ? policyLabel(slug) : key);
  };
  const computed = row.policies.filter((p) => p.incidence.status === "computed" && p.incidence.value !== null);
  const none = row.policies.filter((p) => p.incidence.status === "no_failure_observed").map((p) => label(p.policy.key));
  const missing = row.policies.filter((p) => p.incidence.status === "not_computed").map((p) => label(p.policy.key));
  const parts: string[] = [];
  if (computed.length > 0) {
    const values = computed.map((p) => p.incidence.value ?? 0);
    const hi = Math.max(...values);
    const lo = Math.min(...values);
    const hiNames = listText(computed.filter((p) => p.incidence.value === hi).map((p) => label(p.policy.key)));
    const loNames = listText(computed.filter((p) => p.incidence.value === lo).map((p) => label(p.policy.key)));
    parts.push(
      hi === lo
        ? `missed payments are equally frequent under ${hiNames}`
        : `missed payments are most frequent under ${hiNames} and least under ${loNames}`,
    );
  }
  if (none.length > 0) parts.push(`no failure observed under ${listText(none)}`);
  if (parts.length === 0 && missing.length > 0) return "No policy has a published result here.";
  const tail = missing.length > 0 ? ` The ${listText(missing)} policy is not computed here.` : "";
  const text = parts.join("; ");
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}.${tail}`;
}

function Groups({
  rows,
  selection,
  onPolicy,
  sampledFor,
}: {
  rows: ResilienceRow[];
  selection: Selection;
  onPolicy: (p: PolicyKey) => void;
  sampledFor: (row: ResilienceRow) => StressCell | undefined;
}) {
  return (
    <div className="overview-fields">
      {FUNDING_ORDER.map((f) => {
        const row = rows.find((r) => r.funding.key === f);
        const name = FUNDING_WORDS[f];
        if (!row || !row.computed) {
          return (
            <div key={f} className="overview-fields__none">
              <h3 className="overview-fields__title">{name}</h3>
              <Unavailable height={120}>{reasonText(row?.reason) ?? "No result was published for this lender behaviour."}</Unavailable>
            </div>
          );
        }
        return (
          <TrialFieldGroup
            key={f}
            title={name}
            reading={readingFor(row)}
            items={itemsOf(row, sampledFor(row))}
            selectedKey={POLICY_KEY[selection.policy]}
            onSelect={(key) => POLICY_SLUG[key] && onPolicy(POLICY_SLUG[key])}
          />
        );
      })}
    </div>
  );
}

function SolvencyTable({ rows, selection }: { rows: ResilienceRow[]; selection: Selection }) {
  const data = rows
    .filter((r) => r.computed)
    .flatMap((r) =>
      r.policies.flatMap((p) => {
        const slug = POLICY_SLUG[p.policy.key];
        if (!p.solvency || !slug) return [];
        return [
          {
            key: `${r.funding.key}-${p.policy.key}`,
            condition: `${FUNDING_WORDS[r.funding.key as FundingKey] ?? r.funding.label}, ${lowerFirst(policyLabel(slug))}`,
            positive: p.solvency.positive_nav_share,
            median: p.solvency.nav_ratio_median,
          },
        ];
      }),
    );
  if (data.length === 0) return null;
  return (
    <Disclosure summary="Net asset value at failure, by lender behaviour and policy">
      <DataTable
        caption="Failing trials with positive net asset value, by lender behaviour and policy"
        hideCaption
        rowKey="key"
        columns={[
          { key: "condition", header: "Lender behaviour and policy" },
          {
            key: "positive",
            header: "Failing trials with positive net asset value",
            align: "right",
            num: { count: true },
          },
          {
            key: "median",
            header: "Median net asset value at failure, times opening",
            align: "right",
            num: { digits: 3, interval: true },
          },
        ]}
        rows={data}
        note={`${fundLabel(selection.fund)}, ${marketLabel(selection.market).toLowerCase()} market. Optimising policy results are estimated on a sample and carry no solvency figure.`}
      />
    </Disclosure>
  );
}

export function Incidence({
  data,
  stress,
  config,
  selection,
  onPolicy,
}: {
  data: InstitutionData;
  stress: Loaded<StressData>;
  config: ConfigurationProfile | undefined;
  selection: Selection;
  onPolicy: (p: PolicyKey) => void;
}) {
  const rows = config ? rowsFor(config, selection.market) : [];
  const available = marketAvailable(data, selection);
  // The sampled-trial count of the optimising policy comes from the stress results; fields are
  // held back until those arrive whenever a row shown here needs that count.
  const needsSampled = rows.some((r) => r.computed && hasSampled(r));
  const sampledFor = (row: ResilienceRow) => (config ? sampledCell(stress.data, config, row, data.law.key) : undefined);
  const optimisingShown = rows.some((r) =>
    r.policies.some((p) => p.policy.key === POLICY_KEY.optimising && p.incidence.status !== "not_computed"),
  );

  return (
    <Section
      id="how-often"
      layout="wide"
      reveal={false}
      className="overview-incidence"
      title="How often cash runs out"
      reading="Each mark is one modelled 30-day outcome. Orange marks are outcomes with a missed contractual payment; pale orange shows how far the 95% interval reaches."
    >
      <SelectionBar availability={(s) => marketAvailable(data, s)} dims={["fund", "market"]} label="Fund and market" />
      {!config || !available ? (
        // The conditions line above already reads "Not computed for these conditions", so this
        // block keeps only the reason (overview.css hides its lead words).
        <div className="overview-incidence__none">
          <Unavailable height={320}>
            {reasonText(rows.find((r) => r.reason)?.reason) ?? "No result was published for this fund and market."}
          </Unavailable>
        </div>
      ) : (
        <>
          {needsSampled && stress.loading ? (
            <Loading shape="chart" />
          ) : needsSampled && !stress.data ? (
            <LoadError />
          ) : (
            <Groups rows={rows} selection={selection} onPolicy={onPolicy} sampledFor={sampledFor} />
          )}
          <div className="overview-limits">
            <Note lead="Conditional">{data.conditioning}</Note>
            <Note lead="Negligible failure">{data.numerical_scale}</Note>
            {optimisingShown && <Note lead="Optimising policy">{data.optimising_disclosure}</Note>}
          </div>
          <SolvencyTable rows={rows} selection={selection} />
        </>
      )}
    </Section>
  );
}
