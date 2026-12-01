/*
  Financial labels for every selectable dimension. Internal record identifiers never reach
  the page: data modules map their keys to these slugs, and the page shows only the labels.

  Slugs are what the address bar carries (?fund=reference&funding=tightened&...).
*/

export const FUNDS = [
  { value: "reference", label: "Reference fund (leverage 1.4x, cash buffer 10)", short: "Reference 1.4x" },
  { value: "leverage-2.4", label: "Leverage 2.4x, cash buffer 10", short: "Leverage 2.4x" },
  { value: "leverage-4.4", label: "Leverage 4.4x, cash buffer 10", short: "Leverage 4.4x" },
  { value: "leverage-6.4", label: "Leverage 6.4x, cash buffer 10", short: "Leverage 6.4x" },
  { value: "cash-5", label: "Leverage 1.4x, cash buffer 5", short: "Cash buffer 5" },
  { value: "cash-20", label: "Leverage 1.4x, cash buffer 20", short: "Cash buffer 20" },
] as const;

export const FUNDING = [
  { value: "normal", label: "Normal", short: "Normal" },
  { value: "tightened", label: "Tightened", short: "Tightened" },
  { value: "severe", label: "Severe", short: "Severe" },
] as const;

export const MARKETS = [
  { value: "full-sample", label: "Full-sample", short: "Full-sample" },
  { value: "rate-stressed", label: "Rate-stressed", short: "Rate-stressed" },
  { value: "equity-stressed", label: "Equity-stressed", short: "Equity-stressed" },
] as const;

export const POLICIES = [
  { value: "never-sells", label: "Never sells", short: "Never sells" },
  { value: "waterfall", label: "Waterfall", short: "Waterfall" },
  { value: "buffer", label: "Buffer", short: "Buffer" },
  { value: "borrowed-buffer", label: "Borrowed buffer", short: "Borrowed buffer" },
  { value: "optimising", label: "Optimising", short: "Optimising" },
] as const;

export type FundKey = (typeof FUNDS)[number]["value"];
export type FundingKey = (typeof FUNDING)[number]["value"];
export type MarketKey = (typeof MARKETS)[number]["value"];
export type PolicyKey = (typeof POLICIES)[number]["value"];

type Option = { value: string; label: string; short: string };

function lookup<T extends readonly Option[]>(list: T, value: string): string {
  return list.find((o) => o.value === value)?.label ?? "";
}

export const fundLabel = (v: FundKey) => lookup(FUNDS, v);
export const fundingLabel = (v: FundingKey) => lookup(FUNDING, v);
export const marketLabel = (v: MarketKey) => lookup(MARKETS, v);
export const policyLabel = (v: PolicyKey) => lookup(POLICIES, v);

/** State words used by legends, tables and charts. */
export const STATE_LABEL = {
  free: "Free",
  pledged: "Pledged",
  owed: "Obligation",
  fail: "Shortfall",
  none: "Not computed",
} as const;
export type ResourceState = keyof typeof STATE_LABEL;
