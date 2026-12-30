/*
  Funding: what falls due, and when cash runs out.
  Opening: the question, the verdict for the selected lender behaviour and policy, and the month
  as a cash runway that opens any day as a clock of deadlines. Then lender behaviour, the
  contracts behind each deadline, the obligation missed first and what each contract term does.
*/
import { SelectionBar, useSelection } from "../../app/selection";
import type { CollateralData } from "../../data/collateral";
import { useDataset } from "../../data/core";
import type { FundingData } from "../../data/funding";
import type { InstitutionData } from "../../data/institution";
import { DatasetGate, Loading, LoadError, Num, Opening, Section, Unavailable } from "../../ui";
import { DayView } from "./DayView";
import { BindingObligations, TermLevers } from "./Drivers";
import { findTimeline, siblingTimelines, timelineAvailable } from "./model";
import { Regimes } from "./Regimes";
import { ContractTerms, DaySchedule } from "./Terms";
import { PolicyRow, Verdict } from "./Verdict";
import "./funding.css";

export default function FundingView() {
  const state = useDataset<FundingData>("funding");
  return (
    <div className="funding">
      <DatasetGate state={state} shape="opening">
        {(data) => <FundingPage data={data} />}
      </DatasetGate>
    </div>
  );
}

function FundingPage({ data }: { data: FundingData }) {
  const { selection, setSelection } = useSelection();
  const inst = useDataset<InstitutionData>("institution");
  const collateral = useDataset<CollateralData>("collateral");
  const timeline = findTimeline(data, selection);
  const available = timelineAvailable(data);
  const siblings = siblingTimelines(data, selection);
  const regime = data.regimes.find((r) => r.key === selection.funding) ?? data.regimes[0];

  return (
    <>
      <Opening
        layout="stack"
        className="funding-opening"
        title="When does cash fall short of payments due?"
        lede={
          <>
            Synthetic reference fund, flat market: free cash against every payment due over <Num figure={data.horizon.days} bare /> business days.
          </>
        }
        aside={
          timeline ? (
            <>
              <Verdict timeline={timeline} />
              <div className="funding-opening__conditions">
                <SelectionBar availability={available} dims={["funding"]} label="Day-by-day path under" />
              </div>
              <PolicyRow data={data} siblings={siblings} current={selection.policy} onPick={(policy) => setSelection({ policy })} />
            </>
          ) : undefined
        }
        conditions={timeline ? undefined : <SelectionBar availability={available} dims={["funding", "policy"]} label="Day-by-day path for" />}
        answer={
          timeline ? (
            <DayView key={`${timeline.funding.key}-${timeline.policy.key}`} data={data} timeline={timeline} />
          ) : (
            <div className="funding-missing">
              <Unavailable height={360}>Day-by-day paths exist for the reference fund only. Other funds appear under the failure drivers below.</Unavailable>
            </div>
          )
        }
      />

      <Section
        id="funding-lenders"
        layout="aside"
        title="How lenders tighten funding"
        reading={
          <>
            Stress starts on day <Num figure={data.horizon.stress_start_day} bare /> under tightened and severe lending. Select a column to follow that lender behaviour above.
          </>
        }
        side={
          <p className="funding-regime-note">
            <strong>{regime.label}.</strong> {regime.description}
          </p>
        }
      >
        <Regimes data={data} selected={selection.funding} onSelect={(funding) => setSelection({ funding })} />
      </Section>

      <Section
        id="funding-contracts"
        layout="split"
        title="The contracts behind each deadline"
        reading="Reference fund terms. Amounts in USD millions; times are New York."
      >
        <DaySchedule data={data} />
        <ContractTerms data={data} />
      </Section>

      <Section
        id="funding-binding"
        title="Which obligation breaks first"
        reading="Across modelled 30-day outcomes with market moves: how often each policy misses a payment, and which payment goes first."
      >
        {inst.loading ? <Loading shape="table" /> : inst.data ? <BindingObligations data={data} inst={inst.data} /> : <LoadError />}
      </Section>

      <Section
        id="funding-terms"
        layout="wide"
        title="What one contract term changes"
        reading="Each term changed alone, against the reference terms on the same trials. Modelled under the waterfall and buffer policies."
      >
        <TermLevers data={data} collateral={collateral.data} />
      </Section>
    </>
  );
}
