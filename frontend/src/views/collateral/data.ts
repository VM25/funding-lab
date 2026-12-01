/*
  Collateral view: lookups from the published datasets to the shared selection.
  Dataset keys are matched by position against the shared label lists, so no internal
  key is written here and none reaches the page.
*/
import type { CollateralData } from "../../data/collateral";
import type { Choice } from "../../data/institution";
import type { InstitutionData, ConfigurationProfile, ResilienceRow } from "../../data/institution";
import type { Selection } from "../../app/selection";
import { FUNDING, FUNDS, MARKETS, POLICIES, type FundingKey, type FundKey, type MarketKey, type PolicyKey } from "../../ui";

type Slugs<T extends string> = { fromKey: (c: Choice) => T | undefined };

function slugs<T extends string>(list: Choice[], targets: readonly { value: T }[]): Slugs<T> {
  const map = new Map<string, T>();
  list.forEach((c, i) => {
    const t = targets[i];
    if (t) map.set(c.key, t.value);
  });
  return { fromKey: (c) => map.get(c.key) };
}

export type Lookup = {
  fund: Slugs<FundKey>;
  funding: Slugs<FundingKey>;
  market: Slugs<MarketKey>;
  policy: Slugs<PolicyKey>;
};

export function makeLookup(data: CollateralData): Lookup {
  return {
    fund: slugs(data.configurations, FUNDS),
    funding: slugs(data.funding_regimes, FUNDING),
    market: slugs(data.markets, MARKETS),
    policy: slugs(data.policies, POLICIES),
  };
}

export function collateralConfig(data: CollateralData, fund: FundKey) {
  const i = FUNDS.findIndex((f) => f.value === fund);
  return i >= 0 ? data.configurations[i] : undefined;
}

export function institutionConfig(data: CollateralData, inst: InstitutionData, fund: FundKey): ConfigurationProfile | undefined {
  const c = collateralConfig(data, fund);
  return c ? inst.configurations.find((p) => p.key === c.key) : undefined;
}

export function resilienceRow(lk: Lookup, profile: ConfigurationProfile | undefined, s: Selection): ResilienceRow | undefined {
  return profile?.resilience.find((r) => lk.funding.fromKey(r.funding) === s.funding && lk.market.fromKey(r.market) === s.market);
}

/** True when the published resilience results include this fund, funding and market combination. */
export function hasCell(data: CollateralData, inst: InstitutionData, lk: Lookup, s: Selection): boolean {
  const row = resilienceRow(lk, institutionConfig(data, inst, s.fund), s);
  return Boolean(row?.computed);
}

type CellRecord = { configuration: Choice; funding: Choice; market: Choice };

export function inCell<T extends CellRecord>(rows: T[], data: CollateralData, lk: Lookup, s: Selection): T[] {
  const cfg = collateralConfig(data, s.fund);
  return rows.filter(
    (r) => r.configuration.key === cfg?.key && lk.funding.fromKey(r.funding) === s.funding && lk.market.fromKey(r.market) === s.market,
  );
}

export const policyOrder = (p: PolicyKey | undefined) => POLICIES.findIndex((x) => x.value === p);
