/*
  Overview. Opens on the project's central finding and the chart that shows it: on a market
  that does not move, cash can run out while net asset value stays positive. Below, one job per
  section, each in its own layout family:
    how often cash runs out        aside: conditions and limits beside grouped trial fields
    the principal finding          wide: one statement over a full-width scale to insolvency
    the fund at a glance           split: holdings and pledges | what falls due and the dealers
    what moves the boundary        stack: controls over a full-width lever chart
    ways in                        ruled list of questions in three groups
*/
import { ArrowRightIcon } from "@phosphor-icons/react";
import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { DEFAULT_SELECTION, useSelection, type Selection } from "../../app/selection";
import type { CollateralData } from "../../data/collateral";
import { useDataset } from "../../data/core";
import type { FundingData } from "../../data/funding";
import type { InstitutionData } from "../../data/institution";
import type { StressData } from "../../data/stress";
import { LinkButton, Loading, LoadError, Opening, sourceAttrs, type FundingKey, type PolicyKey } from "../../ui";
import { Glance } from "./Glance";
import { HeroChart, HeroControls, HeroReceipt } from "./Hero";
import { Incidence } from "./Incidence";
import { Levers } from "./Levers";
import { FUND_KEY, configFor, listText, lowerFirst, plainDate, timelineFor } from "./model";
import { Onward } from "./Onward";
import { Solvency } from "./Solvency";
import "./overview.css";

/** The flat-market case that misses a payment, which a first visit opens on. */
const OPENING_CASE: Pick<Selection, "funding" | "policy"> = { funding: "severe", policy: "never-sells" };

/**
 * The shared selection, except that a first visit with no conditions in the address opens on the
 * flat-market case that misses a payment (severe lending, never sells). Any change writes the
 * whole selection to the address, so the other views pick it up.
 */
function useOverviewSelection() {
  const { selection, setSelection, search } = useSelection();
  const [params] = useSearchParams();
  const explicit = params.has("funding") || params.has("policy");
  const effective: Selection = explicit ? selection : { ...selection, ...OPENING_CASE };
  const set = (patch: Partial<Selection>) => setSelection({ ...effective, ...patch });

  // The fund and market bars further down write the whole selection, filling lender behaviour and
  // policy with the site defaults. On a first visit that would move the opening off the case it
  // shows, so a change that arrives with both defaults is put back on that case. The opening's own
  // controls change one of the two at a time and never produce both defaults from it.
  const wasExplicit = useRef(explicit);
  useEffect(() => {
    if (
      !wasExplicit.current &&
      explicit &&
      selection.funding === DEFAULT_SELECTION.funding &&
      selection.policy === DEFAULT_SELECTION.policy
    ) {
      setSelection(OPENING_CASE);
    }
    wasExplicit.current = explicit;
  }, [explicit, selection.funding, selection.policy, setSelection]);

  return { selection: effective, set, search };
}

export default function Overview() {
  const funding = useDataset<FundingData>("funding");
  const institution = useDataset<InstitutionData>("institution");
  const collateral = useDataset<CollateralData>("collateral");
  // The optimising policy's sampled-trial counts are published with the stress results.
  const stress = useDataset<StressData>("stress");
  const { selection, set, search } = useOverviewSelection();
  const [dayState, setDayState] = useState<{ key: string; day: number | null }>({ key: "", day: null });

  const timelines = funding.data?.timelines ?? [];
  const timeline = timelineFor(timelines, selection.funding, selection.policy);
  const caseKey = `${selection.funding}-${selection.policy}`;
  const day = dayState.key === caseKey ? dayState.day : null;
  const setDay = (d: number | null) => setDayState({ key: caseKey, day: d });

  const inst = institution.data;
  const reference = inst?.configurations.find((c) => c.key === FUND_KEY.reference);
  const openingNav = reference?.balance_sheet.rows.find((r) => r.key === "nav")?.value;
  const config = inst ? configFor(inst, selection.fund) : undefined;
  const horizon = inst?.horizon ?? funding.data?.horizon;

  const failing = timelines.filter((t) => t.outcome.failed);
  const hint =
    failing.length > 0
      ? `On this flat market a payment is missed only under ${listText(
          failing.map(
            (t) => `${t.funding.label.replace(/ funding$/i, "").toLowerCase()} lending with the ${lowerFirst(t.policy.label)} policy`,
          ),
        )}.`
      : undefined;

  const failed = funding.error || institution.error;
  const ready = timeline && horizon;

  return (
    <div className="overview">
      <Opening
        className="overview-opening"
        title="Solvent funds can still run out of cash."
        lede={
          <>
            A synthetic leveraged fund through {horizon ? <span {...sourceAttrs(horizon.days)}>{horizon.days.value}</span> : "30"} business
            days of repo, margin and collateral calls, followed day by day.
          </>
        }
        actions={
          <>
            <LinkButton to="/stress" variant="primary">
              Stress results
              <ArrowRightIcon size={16} weight="bold" aria-hidden />
            </LinkButton>
            <LinkButton to="/funding">How a day runs</LinkButton>
          </>
        }
        aside={timeline ? <HeroReceipt timeline={timeline} openingNav={openingNav} hint={hint} /> : undefined}
        conditions={
          <HeroControls funding={selection.funding as FundingKey} policy={selection.policy as PolicyKey} onChange={(patch) => set(patch)} />
        }
        answer={
          failed ? (
            <LoadError />
          ) : ready ? (
            <>
              <HeroChart
                timeline={timeline}
                horizon={horizon}
                opening={reference?.liquidity.free_cash}
                statuses={funding.data?.statuses ?? []}
                day={day}
                onDay={setDay}
                period={`${plainDate(horizon.first_day)} to ${plainDate(horizon.last_day)}`}
              />
              {/* Under 1024px the copy stacks above the chart, so the receipt follows the chart instead. */}
              <div className="overview-receipt-after">
                <HeroReceipt timeline={timeline} openingNav={openingNav} hint={hint} />
              </div>
            </>
          ) : (
            <Loading shape="chart" />
          )
        }
      />

      {inst ? (
        <>
          <Incidence data={inst} stress={stress} config={config} selection={selection} onPolicy={(p) => set({ policy: p })} />
          <Solvency data={inst} selection={selection} />
          <Glance config={config} horizon={inst.horizon} collateral={collateral.data} selection={selection} />
        </>
      ) : institution.error ? (
        <div className="mb-page">
          <LoadError />
        </div>
      ) : (
        <div className="mb-page">
          <Loading shape="chart" />
        </div>
      )}

      {funding.data && <Levers terms={funding.data.contract_terms} selection={selection} />}

      <Onward search={search} />
    </div>
  );
}
