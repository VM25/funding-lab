/*
  Maps the shared selection (address-bar slugs) to the institution records, so the examples on
  this page read published results. Internal keys stay here and never reach the page.
*/
import type { Selection } from "../../app/selection";
import type { ConfigurationProfile, InstitutionData, PolicyResult, ResilienceRow } from "../../data/institution";
import type { PolicyKey } from "../../ui";

export const FUND_KEY: Record<Selection["fund"], string> = {
  reference: "lev14-cash10",
  "leverage-2.4": "lev24-cash10",
  "leverage-4.4": "lev44-cash10",
  "leverage-6.4": "lev64-cash10",
  "cash-5": "lev14-cash5",
  "cash-20": "lev14-cash20",
};

export const MARKET_KEY: Record<Selection["market"], string> = {
  "full-sample": "full",
  "rate-stressed": "rate_stressed",
  "equity-stressed": "equity_stressed",
};

export const POLICY_KEY: Record<PolicyKey, string> = {
  "never-sells": "no_sales",
  waterfall: "waterfall",
  buffer: "buffer",
  "borrowed-buffer": "borrowed_buffer",
  optimising: "rolling_horizon",
};

export const POLICY_SLUG: Record<string, PolicyKey> = Object.fromEntries(
  Object.entries(POLICY_KEY).map(([slug, key]) => [key, slug as PolicyKey]),
);

export function configOf(data: InstitutionData, s: Selection): ConfigurationProfile | undefined {
  return data.configurations.find((c) => c.key === FUND_KEY[s.fund]);
}

export function rowOf(data: InstitutionData, s: Selection): ResilienceRow | undefined {
  return configOf(data, s)?.resilience.find((r) => r.funding.key === s.funding && r.market.key === MARKET_KEY[s.market]);
}

export function policyOf(row: ResilienceRow | undefined, slug: PolicyKey): PolicyResult | undefined {
  return row?.policies.find((p) => p.policy.key === POLICY_KEY[slug]);
}

/** A combination of fund, funding and market with published results. */
export function rowAvailable(data: InstitutionData, s: Selection): boolean {
  return rowOf(data, s)?.computed === true;
}

/** A combination including the policy, with a published failure rate. */
export function policyAvailable(data: InstitutionData, s: Selection): boolean {
  const row = rowOf(data, s);
  const p = policyOf(row, s.policy);
  return row?.computed === true && !!p && p.incidence.status !== "not_computed";
}
