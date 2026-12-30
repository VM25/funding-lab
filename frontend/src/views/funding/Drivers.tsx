/*
  What drives failure.
  BindingObligations: for the fund, lender behaviour and market of the shared selection, how
  often each policy misses a payment within the horizon and which obligation is missed first,
  with that obligation's share of the failing trials.
  TermLevers: each contract term changed alone against the reference terms on the same trials
  (LeverBars), led by the largest distinguishable rise and fall as countable figures; the exact
  counts of funding combinations that fail with no market move sit behind a disclosure.
*/
import { useState } from "react";
import { SelectionBar, conditionsText, dimensionText, useSelection } from "../../app/selection";
import { ChartNum, LeverBars, PolicySwatch, rangeText } from "../../charts";
import type { Figure } from "../../data/core";
import type { CollateralData } from "../../data/collateral";
import type { ContractTermContrast, FundingData } from "../../data/funding";
import type { Choice, InstitutionData } from "../../data/institution";
import {
  DataTable,
  Disclosure,
  Metric,
  Note,
  Num,
  Pick,
  Switch,
  Unavailable,
  formatOutOf,
  fundLabel,
  fundingLabel,
  glossShare,
  marketLabel,
  policyLabel,
  sourceAttrs,
  type PolicyKey,
} from "../../ui";
import {
  POLICY_ORDER,
  distinguishable,
  findResilience,
  fundOf,
  fundingOf,
  marketOf,
  policyOf,
  policyResult,
  reasonText,
  resilienceAvailable,
  termCases,
  type TermCase,
} from "./model";

/* ---------- Which obligation is missed first ---------- */

export function BindingObligations({ data, inst }: { data: FundingData; inst: InstitutionData }) {
  const { selection } = useSelection();
  const available = resilienceAvailable(inst);
  const row = findResilience(inst, selection);

  return (
    <div className="funding-binding">
      <SelectionBar availability={available} dims={["fund", "funding", "market"]} label="Conditions for the missed obligation" />
      {!row || !row.computed ? (
        <Unavailable height={220}>
          {reasonText(row?.reason) ?? "These conditions were not modelled. Nothing is estimated or filled in."}
        </Unavailable>
      ) : (
        <ul className="funding-binding__list" aria-label={`Obligation missed first, ${conditionsText(selection, ["fund", "funding", "market"])}`}>
          {POLICY_ORDER.map((p) => {
            const result = policyResult(row.policies, p);
            const inc = result?.incidence;
            const binding = data.binding_obligations.find(
              (b) =>
                fundOf(b.configuration) === selection.fund &&
                fundingOf(b.funding) === selection.funding &&
                marketOf(b.market) === selection.market &&
                policyOf(b.policy) === p,
            );
            const on = p === selection.policy;
            return (
              <li key={p} className={on ? "funding-bind is-current" : "funding-bind"}>
                <span className="funding-bind__policy">
                  <PolicySwatch policy={p} muted={!on} />
                  {policyLabel(p)}
                </span>
                <span className="funding-bind__inc">
                  <span className="funding-bind__k">Trials with a missed payment</span>
                  {inc ? (
                    <>
                      <Num figure={inc} count />
                      {(inc.status === "computed" || inc.status === "no_failure_observed") && (
                        <span className="funding-bind__gloss" {...sourceAttrs(inc, "gloss")}>
                          {glossShare(inc)}
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="funding-none">Not computed</span>
                  )}
                </span>
                <span className="funding-bind__what">
                  <span className="funding-bind__k">Missed first, most often</span>
                  {binding ? (
                    <>
                      <strong>{binding.leading.obligation.label}</strong>
                      <span className="funding-bind__party">
                        {binding.leading.counterparty.label}, due by {binding.leading.deadline.time}
                      </span>
                    </>
                  ) : inc && inc.status === "no_failure_observed" ? (
                    <span className="funding-bind__party">No failing trial to attribute</span>
                  ) : (
                    <span className="funding-none">Not computed</span>
                  )}
                </span>
                <span className="funding-bind__share">
                  {binding && (
                    <>
                      <span className="funding-bind__k">Share of the failing trials</span>
                      <span className="funding-bind__bar" style={{ width: `${(binding.share.value ?? 0) * 100}%` }} aria-hidden="true" />
                      <Num figure={binding.share} count />
                    </>
                  )}
                </span>
              </li>
            );
          })}
        </ul>
      )}
      <div className="funding-notes">
        <Note tone="stress" lead="Liquidity, not insolvency">
          {data.failure_definition}
        </Note>
        <Note lead="Few failures, wide intervals">
          Shares of the failing trials count failures only, so a policy with few failures gives a wide interval. {data.numerical_scale}
        </Note>
      </div>
    </div>
  );
}

/* ---------- How one contract term moves failure ---------- */

const TERM_POLICIES: PolicyKey[] = ["waterfall", "buffer"];

const caseFund = (c: TermCase) => (c.fund === "reference" ? "Reference fund" : fundLabel(c.fund).split(",")[0]);

function caseLabel(c: TermCase) {
  return `${caseFund(c)}, ${dimensionText("funding", c.funding)}, ${dimensionText("market", c.market)}`;
}

/** The same conditions for the select, whose label names the three parts, so the option fits a phone. */
function caseOption(c: TermCase) {
  return `${caseFund(c)}, ${fundingLabel(c.funding).toLowerCase()}, ${marketLabel(c.market).toLowerCase()}`;
}

function Effect({ row, kind }: { row: ContractTermContrast; kind: "rise" | "fall" }) {
  return (
    <Metric
      label={`${kind === "rise" ? "Largest rise" : "Largest fall"}: ${row.label}`}
      figure={row.variant_incidence}
      tally
      compare={
        <p className="funding-effect__compare">
          <span>
            Reference terms <Num figure={row.reference_incidence} />
          </span>
          {/* The interval is its own item, so on a narrow column "Change" never wraps apart from its value. */}
          <span className={kind === "rise" ? "is-ember" : undefined}>
            Change <ChartNum figure={row.change} />
          </span>
          {row.change.status === "computed" && row.change.lower !== undefined && row.change.upper !== undefined && (
            <span className="funding-effect__interval" {...sourceAttrs(row.change, "interval")}>
              95% interval {rangeText(row.change)}
            </span>
          )}
        </p>
      }
      note={row.every_trial ? undefined : "Estimated on a targeted sample of paired trials."}
    />
  );
}

function FlatTable({ data, collateral }: { data: FundingData; collateral?: CollateralData }) {
  const terms = [...new Set(data.flat_by_variant.map((f) => f.key))];
  const reference = collateral?.flat_outcomes.filter((f) => fundOf(f.configuration) === "reference");
  const pick = (items: { policy: Choice; failing: Figure }[], p: PolicyKey) => items.find((f) => policyOf(f.policy) === p)?.failing;
  const rows = [
    ...(reference ? [{ key: "reference", label: "Reference terms", waterfall: pick(reference, "waterfall"), buffer: pick(reference, "buffer") }] : []),
    ...terms.map((k) => {
      const items = data.flat_by_variant.filter((f) => f.key === k);
      return { key: k, label: items[0].label, waterfall: pick(items, "waterfall"), buffer: pick(items, "buffer") };
    }),
  ];
  const OutOf = ({ figure }: { figure?: Figure }) =>
    !figure ? (
      <span className="funding-none">Not computed</span>
    ) : figure.value === null || figure.trials === undefined ? (
      <Num figure={figure} />
    ) : (
      <span className="mb-figure" {...sourceAttrs(figure)}>
        {formatOutOf(figure.value, figure.trials)}
      </span>
    );
  return (
    <DataTable
      caption="Funding combinations failing on a flat market, by contract term"
      hideCaption
      rowKey="key"
      columns={[
        { key: "label", header: "Contract terms" },
        { key: "waterfall", header: "Waterfall", align: "right", render: (r) => <OutOf figure={r.waterfall} /> },
        { key: "buffer", header: "Buffer", align: "right", render: (r) => <OutOf figure={r.buffer} /> },
      ]}
      rows={rows}
      note="Reference fund on a flat market, over the grid of funding terms. Exact counts. The larger standby limit covers fewer combinations; each count states the total."
    />
  );
}

export function TermLevers({ data, collateral }: { data: FundingData; collateral?: CollateralData }) {
  const { selection } = useSelection();
  const cases = termCases(data);
  const match = cases.find((c) => c.fund === selection.fund && c.funding === selection.funding && c.market === selection.market);
  const fallback = cases.find((c) => c.fund === "reference" && c.funding === "severe") ?? cases[0];
  const [caseKey, setCaseKey] = useState((match ?? fallback).key);
  const [policy, setPolicy] = useState<PolicyKey>(TERM_POLICIES.includes(selection.policy) ? selection.policy : "waterfall");
  const current = cases.find((c) => c.key === caseKey) ?? fallback;

  const policies = new Set(current.rows.map((c) => policyOf(c.policy)));
  const shown = policies.has(policy) ? policy : (TERM_POLICIES.find((p) => policies.has(p)) ?? "waterfall");
  const rows = current.rows.filter((c) => policyOf(c.policy) === shown);
  const sampled = rows.some((r) => !r.every_trial);
  const rises = rows.filter((r) => distinguishable(r.change) && (r.change.value ?? 0) > 0).sort((a, b) => (b.change.value ?? 0) - (a.change.value ?? 0));
  const falls = rows.filter((r) => distinguishable(r.change) && (r.change.value ?? 0) < 0).sort((a, b) => (a.change.value ?? 0) - (b.change.value ?? 0));
  const overnight = rows.some((r) => r.key === "repo_tenor:all_overnight");

  return (
    <div className="funding-levers">
      <div className="funding-levers__controls">
        <Pick
          label="Fund, lender behaviour and market"
          value={current.key}
          options={cases.map((c) => ({ value: c.key, label: caseOption(c) }))}
          onChange={setCaseKey}
        />
        <Switch
          legend="Policy"
          name="funding-term-policy"
          value={shown}
          stack="never"
          options={TERM_POLICIES.map((p) => ({ value: p, label: policyLabel(p), disabled: !policies.has(p), note: policies.has(p) ? undefined : "Not computed" }))}
          onChange={(v) => setPolicy(v as PolicyKey)}
        />
      </div>

      {rows.length === 0 ? (
        <Unavailable height={320}>No contract-term changes were modelled for these conditions and this policy.</Unavailable>
      ) : (
        <>
          <div className="funding-effects">
            {rises[0] ? <Effect row={rises[0]} kind="rise" /> : <p className="funding-effects__none">No single term raises failure by more than the 95% interval allows.</p>}
            {falls[0] ? <Effect row={falls[0]} kind="fall" /> : <p className="funding-effects__none">No single term lowers failure by more than the 95% interval allows.</p>}
          </div>
          <LeverBars
            title="Failure with each term changed alone"
            reading={`${caseLabel(current)}, ${dimensionText("policy", shown)}. Each arrow runs from the reference terms to the changed term; a dashed arrow is not distinguishable from no change.`}
            rows={rows.map((r) => ({
              key: r.key,
              label: r.label,
              reference: r.reference_incidence,
              variant: r.variant_incidence,
              economic: r.variant_economic_incidence ?? undefined,
              change: r.change,
              sublabel: r.every_trial ? undefined : "targeted sample",
            }))}
            order="change"
            scaleControl
          />
        </>
      )}

      <div className="funding-notes">
        <Note lead="Read each change alone">
          Intervals hold for each change separately, not jointly across terms.
          {overnight && " Near-certain failure under all-overnight repo follows from the flat-market path failing, not from rare market moves."}
        </Note>
        {sampled && (
          <Note lead="Targeted samples">
            Rows marked as a targeted sample compare fewer paired trials, weighted towards the trials that matter; the change is estimated, not counted.
          </Note>
        )}
      </div>

      <Disclosure summary="Funding combinations that fail with no market move">
        <FlatTable data={data} collateral={collateral} />
      </Disclosure>
    </div>
  );
}
