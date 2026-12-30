/*
  What moves the boundary most: each contract term changed alone, against the reference terms on
  the same trials, for the reference fund in the rate-stressed market. LeverBars draws each as an
  arrow from the reference share to the share under the changed term.
  Feeds: funding.contract_terms[] (reference_incidence, variant_incidence, change, every_trial).
*/
import { ArrowRightIcon } from "@phosphor-icons/react";
import { useState } from "react";
import type { Selection } from "../../app/selection";
import { LeverBars, type LeverRow } from "../../charts";
import type { ContractTermContrast } from "../../data/funding";
import { LinkButton, Section, Switch, Unavailable, policyLabel, type FundingKey, type PolicyKey } from "../../ui";
import { leversFor, lowerFirst } from "./model";

const LENDERS: { value: FundingKey; label: string }[] = [
  { value: "tightened", label: "Tightened" },
  { value: "severe", label: "Severe" },
];
const POLICIES: PolicyKey[] = ["waterfall", "buffer"];

export function Levers({ terms, selection }: { terms: ContractTermContrast[]; selection: Selection }) {
  const [own, setOwn] = useState<{ funding?: FundingKey; policy?: PolicyKey }>({});
  const funding = own.funding ?? (LENDERS.some((l) => l.value === selection.funding) ? selection.funding : "severe");
  const policy = own.policy ?? (POLICIES.includes(selection.policy) ? selection.policy : "waterfall");
  const list = leversFor(terms, funding, policy);
  const rows: LeverRow[] = list.map((t) => ({
    key: t.key,
    label: t.label,
    reference: t.reference_incidence,
    variant: t.variant_incidence,
    change: t.change,
    sublabel: t.every_trial ? undefined : "targeted sample",
  }));
  const sampleNote = list.find((t) => !t.every_trial && t.change.note)?.change.note;
  const lending = LENDERS.find((l) => l.value === funding)?.label ?? "";

  return (
    <Section
      id="levers"
      layout="stack"
      className="overview-levers"
      title="Which contract terms move the boundary most"
      reading="Each term changed alone, on the same trials as the reference terms. Reference fund, rate-stressed market."
    >
      <div className="overview-levers__controls">
        <Switch
          legend="Lender behaviour"
          value={funding}
          stack="never"
          options={LENDERS}
          onChange={(v) => setOwn((o) => ({ ...o, funding: v as FundingKey }))}
        />
        <Switch
          legend="Policy"
          value={policy}
          stack="never"
          options={POLICIES.map((p) => ({ value: p, label: policyLabel(p) }))}
          onChange={(v) => setOwn((o) => ({ ...o, policy: v as PolicyKey }))}
        />
      </div>
      {rows.length === 0 ? (
        <Unavailable height={280}>No contract-term change was modelled for this lender behaviour and policy.</Unavailable>
      ) : (
        <LeverBars
          title={`Missed payments, ${lending.toLowerCase()} lending, ${lowerFirst(policyLabel(policy))} policy`}
          reading="Arrows run from the reference terms to the changed term: orange where failures rise, light where failures fall, dashed where the change is not distinguishable from zero."
          rows={rows}
          order="change"
          scaleControl
          level={3}
          note={sampleNote ? `Terms marked targeted sample: ${lowerFirst(sampleNote)}` : undefined}
        />
      )}
      <p className="overview-levers__more">
        <LinkButton to="/funding">
          All terms in the funding view
          <ArrowRightIcon size={16} weight="bold" aria-hidden />
        </LinkButton>
      </p>
    </Section>
  );
}
