/*
  Stress view: mapping between the shared selection slugs and the stress dataset keys, and the
  lookups every section uses. Dataset keys stay in selection logic; only labels reach the page.
*/
import type { Figure } from "../../data/core";
import type { AvailabilityRow, Series, StressCell, StressData } from "../../data/stress";
import type { Selection } from "../../app/selection";
import { FUNDS, FUNDING, MARKETS, POLICIES, type FundKey, type FundingKey, type MarketKey, type PolicyKey } from "../../ui";

export const FUND_KEY: Record<FundKey, string> = {
  reference: "lev14-cash10",
  "leverage-2.4": "lev24-cash10",
  "leverage-4.4": "lev44-cash10",
  "leverage-6.4": "lev64-cash10",
  "cash-5": "lev14-cash5",
  "cash-20": "lev14-cash20",
};

export const FUNDING_KEY: Record<FundingKey, string> = { normal: "normal", tightened: "tightened", severe: "severe" };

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

function invert<K extends string>(map: Record<K, string>): Record<string, K> {
  const out: Record<string, K> = {};
  for (const k of Object.keys(map) as K[]) out[map[k]] = k;
  return out;
}

export const FUND_SLUG = invert(FUND_KEY);
export const FUNDING_SLUG = invert(FUNDING_KEY);
export const MARKET_SLUG = invert(MARKET_KEY);
export const POLICY_SLUG = invert(POLICY_KEY);

/** The law of daily market moves behind the main results: fat-tailed. */
export const MAIN_LAW = "student_t";

export const fundShort = (slug: FundKey) => FUNDS.find((f) => f.value === slug)?.short ?? "";
export const fundLong = (slug: FundKey) => FUNDS.find((f) => f.value === slug)?.label ?? "";
export const fundingText = (slug: FundingKey) => FUNDING.find((f) => f.value === slug)?.label ?? "";
export const marketText = (slug: MarketKey) => MARKETS.find((f) => f.value === slug)?.label ?? "";
export const policyText = (slug: PolicyKey) => POLICIES.find((f) => f.value === slug)?.label ?? "";

export function comboKey(s: Pick<Selection, "fund" | "funding" | "market">): string {
  return `${FUND_KEY[s.fund]}|${FUNDING_KEY[s.funding]}|${MARKET_KEY[s.market]}`;
}

export function cellKey(s: Selection, law = MAIN_LAW): string {
  return `${comboKey(s)}|${law}|${POLICY_KEY[s.policy]}`;
}

export type StressIndex = {
  data: StressData;
  cell: (s: Selection, law?: string) => StressCell | undefined;
  row: (s: Pick<Selection, "fund" | "funding" | "market">) => AvailabilityRow | undefined;
  available: (s: Selection) => boolean;
  /** Plain reason why a combination has no result. */
  reason: (s: Selection) => string | undefined;
};

export function buildIndex(data: StressData): StressIndex {
  const cells = new Map(data.cells.map((c) => [c.key, c]));
  const rows = new Map(data.availability.map((r) => [r.key, r]));
  const cell = (s: Selection, law = MAIN_LAW) => cells.get(cellKey(s, law));
  const row = (s: Pick<Selection, "fund" | "funding" | "market">) => rows.get(comboKey(s));
  return {
    data,
    cell,
    row,
    available: (s) => cells.has(cellKey(s)),
    reason: (s) => {
      const r = row(s);
      if (!r) return undefined;
      if (r.status === "not_computed") return r.reason;
      const p = r.policies?.find((x) => x.key === POLICY_KEY[s.policy]);
      return p?.status === "not_computed" ? p.reason : undefined;
    },
  };
}

/**
  The published register of failure incidence. Every policy's share of trials with a missed
  payment cites one of its claims; a policy with no claim under a set of conditions was not
  computed there (institution.json publishes that absence as this same not-computed record).
*/
const INCIDENCE_CLAIMS = { file: "data/study/claim_register/failure_incidence.json", field: "payload.claims" };

/**
  The words "Not computed" for a policy without a result, as a Figure with no value. It carries
  no result: only the published reason, and the claim register whose claims hold no result for
  this policy under these conditions.
*/
export function notComputedFigure(index: StressIndex, s: Selection): Figure {
  return {
    value: null,
    unit: "share",
    status: "not_computed",
    source: INCIDENCE_CLAIMS,
    note: index.reason(s) ?? "This combination was not modelled; no figure is filled in.",
  };
}

/** One day of a published day-by-day series as a figure, keeping its source. */
export function dayFigure(series: Series, day: number): Figure {
  const value = series.values[day] ?? null;
  return {
    value,
    unit: series.unit,
    status: value === null ? "not_applicable" : series.status,
    source: { file: series.source.file, field: `${series.source.field}, day ${day}` },
    note: series.note,
  };
}

/** True when the figure records at least one failure. */
export function hasFailures(f: Figure | undefined): boolean {
  if (!f || f.status !== "computed") return false;
  return f.events !== undefined ? f.events > 0 : (f.value ?? 0) > 0;
}

/**
  A mean number of business days with decimals. The shared day formatter rounds to whole days,
  so the figure is shown as a plain decimal; source and unrounded value are kept.
*/
export function asDecimal(f: Figure): Figure {
  return { ...f, unit: "ratio" };
}

/** A weighted estimate from a targeted sample (the optimising policy). */
export function isSampled(cell: StressCell | undefined): boolean {
  return !!cell && cell.estimation.key !== "every_trial";
}
