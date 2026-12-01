/*
  Reverse stress view: mapping from dataset keys to the shared selection slugs, and the layout
  of the funding-point map. Keys are used for lookups only; the page shows labels.
*/
import type { Selection } from "../../app/selection";
import type { FundKey, PolicyKey } from "../../ui";
import type { Figure } from "../../data/core";
import type { Coverage, FrontierPoint, OutcomeKey, ReverseData, SearchResult } from "../../data/reverse";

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

/** Phasing searched across every funding point of the reference fund. */
export const FRONTIER_RAMP = "5";

/** How one result is drawn. Every kind has a distinct shape or pattern, not only a colour. */
export type CellKind = "severity" | "flat" | "negligible" | "unconverged" | "none-found" | "not-computed";

export function kindOf(outcome: OutcomeKey | undefined): CellKind {
  switch (outcome) {
    case "failure_found":
      return "severity";
    case "flat_path_failure":
      return "flat";
    case "numerical_only":
      return "negligible";
    case "unconverged":
      return "unconverged";
    case "no_failure_found":
      return "none-found";
    default:
      return "not-computed";
  }
}

export const KIND_ORDER: CellKind[] = ["severity", "flat", "negligible", "unconverged", "none-found", "not-computed"];

/** Is the lattice-wide map published for this policy (reference fund, five-day phasing)? */
export function hasFrontier(data: ReverseData, policy: PolicyKey): boolean {
  return data.frontier.policies.some((p) => p.key === POLICY_KEY[policy]);
}

export function frontierAvailability(data: ReverseData) {
  return (s: Selection) => hasFrontier(data, s.policy);
}

export function coverageFor(data: ReverseData, fund: string, policy: string, ramp: string): Coverage | undefined {
  return data.coverage.find((c) => c.fund.key === fund && c.policy.key === policy && c.ramp.key === ramp);
}

export function resultAt(point: FrontierPoint, policy: PolicyKey): SearchResult | undefined {
  return point.results[POLICY_KEY[policy]];
}

/* ---- Map layout ---------------------------------------------------------------------- */

/** Coordinates on the rows (outer, inner) and on the columns (outer to inner). */
const ROW_COORDS = ["overnight_rollover", "repo_haircut"];
const COL_COORDS = ["standby_limit", "uncommitted_availability", "term_renewal", "ia_multiplier"];
/** Ordered from the most generous level to the harshest, so harsher terms lie down and right. */
const REVERSED = new Set(["standby_limit"]);

export type Level = { key: string; label: string };
export type Tier = { coord: number; label: string; levels: Level[] };

export type MapLayout = {
  rowTiers: Tier[];
  colTiers: Tier[];
  /** Level index per row tier for each row, and per column tier for each column. */
  rows: number[][];
  cols: number[][];
  /** Point at (row, column). */
  at: (row: number, col: number) => FrontierPoint | undefined;
  /** Row and column of a point key. */
  position: Map<string, [number, number]>;
};

function product(sizes: number[]): number[][] {
  return sizes.reduce<number[][]>((acc, n) => acc.flatMap((prefix) => Array.from({ length: n }, (_, i) => [...prefix, i])), [[]]);
}

export function buildLayout(data: ReverseData): MapLayout {
  const coords = data.fundingCoordinates;
  const tier = (key: string): Tier => {
    const coord = coords.findIndex((c) => c.key === key);
    const c = coords[coord];
    const levels = c.levels.map((l) => ({ key: l.key, label: l.label }));
    return { coord, label: c.label, levels: REVERSED.has(key) ? [...levels].reverse() : levels };
  };
  const rowTiers = ROW_COORDS.map(tier);
  const colTiers = COL_COORDS.map(tier);
  const rows = product(rowTiers.map((t) => t.levels.length));
  const cols = product(colTiers.map((t) => t.levels.length));

  const byLevels = new Map(data.frontier.points.map((p) => [p.levels.join("|"), p]));
  const grid: (FrontierPoint | undefined)[][] = rows.map((r) =>
    cols.map((c) => {
      const levels = coords.map(() => "");
      rowTiers.forEach((t, k) => (levels[t.coord] = t.levels[r[k]].key));
      colTiers.forEach((t, k) => (levels[t.coord] = t.levels[c[k]].key));
      return byLevels.get(levels.join("|"));
    }),
  );
  const position = new Map<string, [number, number]>();
  grid.forEach((row, i) => row.forEach((p, j) => p && position.set(p.key, [i, j])));
  return { rowTiers, colTiers, rows, cols, at: (i, j) => grid[i]?.[j], position };
}

/** The named point for a funding regime slug, with no standby facility. */
export function namedPoint(data: ReverseData, regime: string): FrontierPoint | undefined {
  const standby = data.fundingCoordinates.findIndex((c) => c.key === "standby_limit");
  return data.frontier.points.find((p) => p.named?.key === regime && Number(p.levels[standby]) === 0);
}

/** Terms of a point in coordinate order, as label and level label. */
export function termsOf(data: ReverseData, point: FrontierPoint): { key: string; term: string; level: string; figure?: Figure }[] {
  return data.fundingCoordinates.map((c, k) => {
    const level = c.levels.find((l) => l.key === point.levels[k]);
    return { key: c.key, term: c.label, level: level?.label ?? "", figure: level?.value };
  });
}
