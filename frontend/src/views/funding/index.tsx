import { useMemo, useState } from "react";
import "./funding.css";
import { SelectionBar, useSelection } from "../../app/selection";
import type { CollateralData } from "../../data/collateral";
import { useDataset } from "../../data/core";
import type { FundingData, Timeline } from "../../data/funding";
import type { InstitutionData } from "../../data/institution";
import type { MetaData } from "../../data/meta";
import { Band, DatasetGate, LoadError, Notice, Num, Placeholder, Statement, Unavailable, formatDay, formatUsdM } from "../../ui";
import { DayPanel, DayStepper } from "./DayPanel";
import { BindingObligations, ContractTermsEffect } from "./Drivers";
import { LedgerChart, type Marker } from "./LedgerChart";
import { findTimeline, ledgerDays, policyOf, timelineAvailable } from "./model";
import { ContractTerms, DayClock, Regimes } from "./Terms";

const QUESTION = "When does cash fall short of payments due?";

export default function FundingView() {
  const state = useDataset<FundingData>("funding");
  return (
    <div className="mb-page funding">
      <DatasetGate state={state} shape="statement">
        {(data) => <FundingPage data={data} />}
      </DatasetGate>
    </div>
  );
}

function FundingPage({ data }: { data: FundingData }) {
  const { selection, setSelection } = useSelection();
  const meta = useDataset<MetaData>("meta");
  const inst = useDataset<InstitutionData>("institution");
  const collateral = useDataset<CollateralData>("collateral");
  const timeline = findTimeline(data, selection);
  const available = timelineAvailable(data);

  return (
    <>
      <Statement
        question={QUESTION}
        controls={
          <div className="funding__controls">
            <SelectionBar availability={available} dims={["fund", "funding", "policy"]} label="Selection for the day-by-day ledger" />
            <p className="funding__context">
              Reference fund on a market held flat for <Num figure={data.horizon.days} bare /> business days. One modelled path, not a likelihood.
            </p>
          </div>
        }
        answer={
          timeline ? (
            <div className="funding__answer">
              <Verdict timeline={timeline} />
              <p className="funding__answer-cap">
                <VerdictCaption timeline={timeline} />
              </p>
            </div>
          ) : (
            <Unavailable>{unavailableReason(selection.fund)}</Unavailable>
          )
        }
      >
        {!timeline && selection.fund !== "reference" && (
          <p>
            <button type="button" className="mb-button mb-press" onClick={() => setSelection({ fund: "reference" })}>
              Show the reference fund
            </button>
          </p>
        )}
      </Statement>

      {timeline && <Ledger key={`${timeline.funding.key}-${timeline.policy.key}`} data={data} timeline={timeline} />}

      <DayClock data={data} />

      <ContractTerms data={data} />

      <Band tone="field" labelledBy="funding-regimes-h">
        <Regimes data={data} selected={selection.funding} />
      </Band>

      <Band tone="deep" labelledBy="funding-binding-h">
        {inst.loading ? (
          <Placeholder shape="table" />
        ) : inst.data ? (
          <BindingObligations data={data} inst={inst.data} />
        ) : (
          <LoadError />
        )}
      </Band>

      <ContractTermsEffect data={data} collateral={collateral.data} />

      <div className="funding__standing">
        {meta.data ? (
          <>
            <p>{meta.data.statements.synthetic}</p>
            <p>
              {meta.data.statements.currency} {meta.data.statements.conditioning}
            </p>
          </>
        ) : (
          <p>The fund is synthetic. Every result is modelled under stated assumptions and describes no actual fund.</p>
        )}
        <p>{data.numerical_scale}</p>
      </div>
    </>
  );
}

function unavailableReason(fund: string) {
  return fund === "reference"
    ? "No day-by-day ledger exists for this funding regime and policy."
    : "Day-by-day ledgers exist for the reference fund only. Other funds appear in the failure drivers below.";
}

function Verdict({ timeline }: { timeline: Timeline }) {
  const o = timeline.outcome;
  if (o.failed && o.failure_day) {
    return (
      <div className="funding__verdict is-failed">
        <span className="funding__verdict-day">
          Day <Num figure={o.failure_day} bare size="poster" />
        </span>
      </div>
    );
  }
  return (
    <div className="funding__verdict">
      <span className="funding__verdict-word">No payment missed</span>
      <span className="funding__verdict-sub">
        Lowest headroom <Num figure={o.min_headroom} size="large" />
      </span>
    </div>
  );
}

function VerdictCaption({ timeline }: { timeline: Timeline }) {
  const o = timeline.outcome;
  if (o.failed) {
    const solvent = (o.nav_at_failure?.value ?? 0) > 0;
    return (
      <>
        <strong>{o.obligation?.label}</strong> owed to the {o.counterparty?.label.toLowerCase()} is missed at the {o.deadline?.time} deadline:{" "}
        {o.unmet_amount && <Num figure={o.unmet_amount} />} unmet
        {timeline.resources_at_failure && (
          <>
            {" "}
            of <Num figure={timeline.resources_at_failure.amount_due} /> due
          </>
        )}
        .{" "}
        {o.nav_at_failure && (
          <>
            NAV at that moment <Num figure={o.nav_at_failure} />: {solvent ? "a liquidity failure while solvent." : "insolvent as well."}
          </>
        )}
      </>
    );
  }
  return (
    <>
      Cash covers every payment to the end of the horizon on the flat market. Free cash at the final close{" "}
      {o.terminal_free_cash && <Num figure={o.terminal_free_cash} />}
      {o.terminal_free_cash_net && o.terminal_free_cash && o.terminal_free_cash_net.value !== o.terminal_free_cash.value && (
        <>
          , or <Num figure={o.terminal_free_cash_net} /> net of borrowing taken that day
        </>
      )}
      .
    </>
  );
}

function Ledger({ data, timeline }: { data: FundingData; timeline: Timeline }) {
  const days = useMemo(() => (timeline.ledger ? ledgerDays(data, timeline.ledger) : []), [data, timeline]);
  const o = timeline.outcome;
  const failureDay = o.failed ? (o.failure_day?.value ?? undefined) : undefined;
  const lowest = days.reduce((best, d) => ((d.headroom.value ?? 0) < (best.headroom.value ?? 0) ? d : best), days[0]);
  const [day, setDay] = useState<number>(failureDay ?? lowest?.day ?? 1);
  const horizon = data.horizon.days.value ?? 30;

  if (!timeline.ledger || days.length === 0) {
    return (
      <section className="funding__ledger">
        <Notice title="Outcome only">Day-by-day detail is not available for this case; the outcome above stands on its own.</Notice>
      </section>
    );
  }

  const markers: Marker[] = [];
  const stress = data.horizon.stress_start_day.value;
  if (stress !== null && timeline.funding.key !== "normal") markers.push({ day: stress, label: "Funding stress starts" });
  for (const t of data.repo.tranches) {
    if (t.maturity_day?.value) markers.push({ day: t.maturity_day.value, label: t.label });
  }
  markers.sort((a, b) => a.day - b.day);

  const first = days[0].day;
  const last = days[days.length - 1].day;
  const clamp = (d: number) => Math.min(last, Math.max(first, d));
  const current = days.find((d) => d.day === day) ?? days[0];
  const policy = policyOf(timeline.policy);
  const fundingWord = timeline.funding.label.toLowerCase();

  const reading = o.failed
    ? `Free cash stands above the line and obligations hang below it; on ${formatDay(failureDay ?? 0).toLowerCase()} the amount due exceeds the cash and the unmet part crosses the line.`
    : `Free cash stands above the line and obligations hang below it; cash stays above the line on every day to ${formatDay(horizon).toLowerCase()}.`;

  return (
    <section className="funding__ledger" aria-label="Day-by-day ledger">
      <LedgerChart
        title={`Cash and obligations by business day: ${timeline.policy.label}, ${fundingWord}`}
        reading={reading}
        horizon={horizon}
        days={days}
        markers={markers}
        failure={
          o.failed && failureDay !== undefined && o.unmet_amount
            ? { day: failureDay, unmet: o.unmet_amount, label: `${o.obligation?.label ?? "Payment"} missed, ${formatUsdM(o.unmet_amount.value ?? 0)} unmet` }
            : undefined
        }
        selectedDay={current.day}
        onSelect={(d) => setDay(clamp(d))}
      />
      <DayStepper day={current.day} first={first} last={last} horizon={data.horizon.days} onChange={(d) => setDay(clamp(d))} />
      <DayPanel day={current} timeline={timeline} />
      <div className="funding__notes">
        <Notice title="Flat market">Prices and rates do not move over the horizon, so the path shows the timing of cash, not how likely a failure is.</Notice>
        {(policy === "optimising" || timeline.disclosure) && (
          <Notice title="Optimising policy">{timeline.disclosure ?? data.optimising_disclosure}</Notice>
        )}
      </div>
    </section>
  );
}
