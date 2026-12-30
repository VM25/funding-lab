/*
  Overview data helpers. Dataset keys map to the shared selection slugs here and never reach the
  page; only labels do. Nothing here computes a result: every number shown is a dataset Figure.
*/
import type { Selection } from "../../app/selection";
import type { CollateralData } from "../../data/collateral";
import type { Figure } from "../../data/core";
import type { ContractTermContrast, Timeline } from "../../data/funding";
import type { ConfigurationProfile, InstitutionData, ResilienceRow } from "../../data/institution";
import type { FundKey, FundingKey, MarketKey, PolicyKey } from "../../ui";

export const FUND_KEY: Record<FundKey, string> = {
  reference: "lev14-cash10",
  "leverage-2.4": "lev24-cash10",
  "leverage-4.4": "lev44-cash10",
  "leverage-6.4": "lev64-cash10",
  "cash-5": "lev14-cash5",
  "cash-20": "lev14-cash20",
};
export const FUND_SLUG: Record<string, FundKey> = Object.fromEntries(Object.entries(FUND_KEY).map(([k, v]) => [v, k as FundKey]));

export const MARKET_KEY: Record<MarketKey, string> = {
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
export const POLICY_SLUG: Record<string, PolicyKey> = Object.fromEntries(Object.entries(POLICY_KEY).map(([k, v]) => [v, k as PolicyKey]));

export const FUNDING_ORDER: FundingKey[] = ["normal", "tightened", "severe"];
export const POLICY_ORDER: PolicyKey[] = ["never-sells", "waterfall", "buffer", "borrowed-buffer", "optimising"];

export function configFor(data: InstitutionData, fund: FundKey): ConfigurationProfile | undefined {
  return data.configurations.find((c) => c.key === FUND_KEY[fund]);
}

/** Rows of one fund in one market, in lender order normal, tightened, severe. */
export function rowsFor(config: ConfigurationProfile, market: MarketKey): ResilienceRow[] {
  return config.resilience
    .filter((r) => r.market.key === MARKET_KEY[market])
    .sort((a, b) => FUNDING_ORDER.indexOf(a.funding.key as FundingKey) - FUNDING_ORDER.indexOf(b.funding.key as FundingKey));
}

/** A fund and market have results when any lender behaviour was computed for them. */
export function marketAvailable(data: InstitutionData, s: Selection): boolean {
  const config = configFor(data, s.fund);
  return !!config && config.resilience.some((r) => r.computed && r.market.key === MARKET_KEY[s.market]);
}

/** The plain reason without its leading "Not computed:", which the page already shows. */
export function reasonText(figure: Figure | undefined): string | undefined {
  const note = figure?.note;
  if (!note) return undefined;
  const trimmed = note.replace(/^Not computed:\s*/i, "");
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}

/** The flat-market case of the reference fund for one lender behaviour and policy. */
export function timelineFor(timelines: Timeline[], funding: FundingKey, policy: PolicyKey): Timeline | undefined {
  return timelines.find((t) => t.funding.key === funding && t.policy.key === POLICY_KEY[policy]);
}

/** Free lending value of each asset under one lender behaviour (collateral dataset). */
export function lendingFor(collateral: CollateralData | undefined, fund: FundKey, funding: FundingKey) {
  const config = collateral?.configurations.find((c) => c.key === FUND_KEY[fund]);
  const map = new Map<string, Figure | null>();
  config?.capacity.forEach((cap) => {
    const entry = cap.repo_lending_value.find((r) => r.key === funding);
    map.set(cap.asset.key, entry ? entry.value : null);
  });
  return { map, config };
}

/** Contract-term contrasts of the reference fund, rate-stressed market, for one lender behaviour and policy. */
export function leversFor(terms: ContractTermContrast[], funding: FundingKey, policy: PolicyKey): ContractTermContrast[] {
  return terms.filter(
    (t) =>
      t.configuration.key === FUND_KEY.reference &&
      t.market.key === MARKET_KEY["rate-stressed"] &&
      t.funding.key === funding &&
      t.policy.key === POLICY_KEY[policy],
  );
}

/** Plain date, for dates the datasets carry as ISO text. */
export function plainDate(iso: string): string {
  const d = new Date(`${iso}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return iso;
  return new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }).format(d);
}

export function listText(items: string[]): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

export const lowerFirst = (text: string) => (text ? text.charAt(0).toLowerCase() + text.slice(1) : text);
