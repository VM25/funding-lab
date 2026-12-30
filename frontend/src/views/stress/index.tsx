/*
  Stress view: how often the fund misses a contractual payment or delivery under stress, for the
  selected fund, lender behaviour, market and policy, and what lies behind that share.

  Opening       Hero.tsx          field of modelled outcomes and the lead figure
  Policies      PolicyFields.tsx  five fields side by side; paired differences in a disclosure
  Map           ConditionMap.tsx  every combination, computed or not, as a selector
  Survival      Survival.tsx      share still paying at the horizon, mean days, survivors at day 30
  Headroom      Headroom.tsx      lowest headroom by policy, and what is missed on a failure
  Solvency      Solvency.tsx      liquidity failure against insolvency
  Tails         TailLaw.tsx       fat-tailed against normal-distribution moves
  Catalogue     Catalogue.tsx     deterministic scenarios, counts and outcomes by policy
  Paths         Paths.tsx         one scenario day by day, with a scrubber
*/
import { useMemo } from "react";
import type { StressData } from "../../data/stress";
import { useDataset } from "../../data/core";
import { DatasetGate } from "../../ui";
import { buildIndex } from "./model";
import { Hero } from "./Hero";
import { PolicyFields } from "./PolicyFields";
import { ConditionMap } from "./ConditionMap";
import { Survival } from "./Survival";
import { Headroom } from "./Headroom";
import { Solvency } from "./Solvency";
import { TailLaw } from "./TailLaw";
import { Catalogue } from "./Catalogue";
import { Paths } from "./Paths";
import "./stress.css";

function Body({ data }: { data: StressData }) {
  const index = useMemo(() => buildIndex(data), [data]);
  return (
    <>
      <Hero index={index} />
      <PolicyFields index={index} />
      <ConditionMap index={index} />
      <Survival index={index} />
      <Headroom index={index} />
      <Solvency index={index} />
      <TailLaw index={index} />
      <Catalogue />
      <Paths horizon={data.horizonDays.value ?? 30} />
    </>
  );
}

export default function StressView() {
  const state = useDataset<StressData>("stress");
  return (
    <div className="stress">
      <DatasetGate state={state} shape="opening">
        {(data) => <Body data={data} />}
      </DatasetGate>
    </div>
  );
}
