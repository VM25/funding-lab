/*
  Collateral view: lookups from the published records to the shared selection.
  Record keys are matched by position against the shared label lists in ui/labels.ts, so no
  internal key is written here and none reaches the page.
*/
import type { CollateralData } from "../../data/collateral";
import type { Figure } from "../../data/core";
import type { Choice, ConfigurationProfile, InstitutionData, PolicyResult, ResilienceRow } from "../../data/institution";
import type { Selection } from "../../app/selection";
import { FUNDING, FUNDS, MARKETS, POLICIES, type FundingKey, type FundKey, type MarketKey, type PolicyKey } from "../../ui";

type Slugs<T extends string> = { fromKey: (c: Choice | undefined) => T | undefined; toKey: (slug: T) => string | undefined };

function slugs<T extends string>(list: Choice[], targets: readonly { value: T }[]): Slugs<T> {
  const from = new Map<string, T>();
  const to = new Map<T, string>();
  list.forEach((c, i) => {
    const t = targets[i];
    if (!t) return;
    from.set(c.key, t.value);
    to.set(t.value, c.key);
  });
  return { fromKey: (c) => (c ? from.get(c.key) : undefined), toKey: (s) => to.get(s) };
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

export type CollateralConfig = CollateralData["configurations"][number];

export function collateralConfig(data: CollateralData, fund: FundKey): CollateralConfig | undefined {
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

/** True when the published resilience results include this fund, lender behaviour and market. */
export function hasCell(data: CollateralData, inst: InstitutionData, lk: Lookup, s: Selection): boolean {
  return Boolean(resilienceRow(lk, institutionConfig(data, inst, s.fund), s)?.computed);
}

type CellRecord = { configuration: Choice; funding: Choice; market: Choice };

/** Records of the selected fund, lender behaviour and market. */
export function inCell<T extends CellRecord>(rows: T[], data: CollateralData, lk: Lookup, s: Selection): T[] {
  const cfg = collateralConfig(data, s.fund);
  return rows.filter((r) => r.configuration.key === cfg?.key && lk.funding.fromKey(r.funding) === s.funding && lk.market.fromKey(r.market) === s.market);
}

export const policyOrder = (p: PolicyKey | undefined) => (p ? POLICIES.findIndex((x) => x.value === p) : 99);

export function byPolicy<T>(xs: T[], key: (x: T) => PolicyKey | undefined): T[] {
  return [...xs].sort((a, b) => policyOrder(key(a)) - policyOrder(key(b)));
}

export type PolicyRow = PolicyResult & { slug: PolicyKey | undefined };

export function policyRows(lk: Lookup, row: ResilienceRow | undefined): PolicyRow[] {
  if (!row?.computed) return [];
  return byPolicy(
    row.policies.map((p) => ({ ...p, slug: lk.policy.fromKey(p.policy) })),
    (p) => p.slug,
  );
}

/** A dataset reason without its leading "Not computed:", which the outlined block already states. */
export function reasonText(note?: string): string | undefined {
  if (!note) return undefined;
  const rest = note.replace(/^Not computed[:.]\s*/i, "");
  return rest.charAt(0).toUpperCase() + rest.slice(1);
}

export const ok = (f: Figure | null | undefined): f is Figure => !!f && f.status === "computed" && f.value !== null;
export const val = (f: Figure | null | undefined) => (ok(f) ? (f.value as number) : 0);
