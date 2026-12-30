/*
  Reverse stress: mapping from dataset keys to the shared selection slugs, and small lookups.
  Keys are used for lookups only; the page shows labels.
*/
import type { Selection } from "../../app/selection";
import type { Figure } from "../../data/core";
import type { Coverage, FrontierPoint, OutcomeKey, ReverseData, SearchResult } from "../../data/reverse";
import type { FundKey, PolicyKey } from "../../ui";

/** Dataset fund keys by shared fund slug. */
export const FUND_KEY: Record<FundKey, string> = {
  reference: "lev14-cash10",
  "leverage-2.4": "lev24-cash10",
  "leverage-4.4": "lev44-cash10",
  "leverage-6.4": "lev64-cash10",
  "cash-5": "lev14-cash5",
  "cash-20": "lev14-cash20",
};

/** Dataset policy keys by shared policy slug. */
export const POLICY_KEY: Record<PolicyKey, string> = {
  "never-sells": "no_sales",
  waterfall: "waterfall",
  buffer: "buffer",
  "borrowed-buffer": "borrowed_buffer",
  optimising: "rolling_horizon",
};

export const POLICY_ORDER: PolicyKey[] = ["never-sells", "waterfall", "buffer", "borrowed-buffer", "optimising"];

export const slugOfPolicy = (key: string): PolicyKey | undefined => POLICY_ORDER.find((p) => POLICY_KEY[p] === key);

/** Phasing searched across every funding point of the reference fund. */
export const FRONTIER_RAMP = "5";

/** Severity cut points of the map's ramp steps 1 to 4 (the BreakingMap default). */
export const BINS: [number, number, number] = [2, 4, 6];

export type Kind = OutcomeKey | "missing";

export function kindOf(result: SearchResult | undefined): Kind {
  return result ? result.outcome.key : "missing";
}

/** Ramp step 1 (most fragile) to 4 for a found failure. */
export function stepOf(severity: number): 1 | 2 | 3 | 4 {
  if (severity < BINS[0]) return 1;
  if (severity < BINS[1]) return 2;
  if (severity < BINS[2]) return 3;
  return 4;
}

/** Short words for one outcome, for small cells. */
export const SHORT: Record<Kind, string> = {
  failure_found: "Failure found",
  flat_path_failure: "Fails with no shock",
  numerical_only: "Negligible failure",
  unconverged: "Not settled",
  no_failure_found: "None found",
  not_computed: "Not computed",
  missing: "Not computed",
};

/** Is the map of every funding point published for this policy? */
export function hasFrontier(data: ReverseData, policy: PolicyKey): boolean {
  return data.frontier.policies.some((p) => p.key === POLICY_KEY[policy]);
}

export function frontierAvailability(data: ReverseData) {
  return (s: Selection) => hasFrontier(data, s.policy);
}

export function coverageFor(data: ReverseData, fund: string, policy: string, ramp: string): Coverage | undefined {
  return data.coverage.find((c) => c.fund.key === fund && c.policy.key === policy && c.ramp.key === ramp);
}

/** Index of a funding term in the point's level list. */
export function coordIndex(data: ReverseData, key: string): number {
  return data.fundingCoordinates.findIndex((c) => c.key === key);
}

/** Terms of a point in coordinate order: term name, level words and the level figure. */
export function termsOf(data: ReverseData, point: FrontierPoint): { key: string; term: string; level: string; figure?: Figure }[] {
  return data.fundingCoordinates.map((c, k) => {
    const level = c.levels.find((l) => l.key === point.levels[k]);
    return { key: c.key, term: c.label, level: level?.label ?? "", figure: level?.value };
  });
}

/** Of the points whose day-by-day failure path is published for this policy, the one with the smallest shock. */
export function replayPoint(data: ReverseData, policyKey: string): FrontierPoint | undefined {
  const withPath = data.frontier.points.filter((p) => p.results[policyKey]?.replay);
  return withPath.sort((a, b) => (a.results[policyKey]?.severity?.value ?? 0) - (b.results[policyKey]?.severity?.value ?? 0))[0];
}

/** USD millions with enough decimals to show a small shortfall. */
export const usdDigits = (v: number | null | undefined) => (v !== null && v !== undefined && Math.abs(v) < 0.1 ? 4 : 2);
